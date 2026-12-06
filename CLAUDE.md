# CLAUDE.md

## What this is

`gvi_ws` (decargroup) is the code for the RA-L 2026 paper *Gaussian Variational Inference With Non-Gaussian
Factors for State Estimation: A UWB Localization Case Study*. It implements an exactly sparse Gaussian
variational inference (ESGVI) batch estimator on SE(2) using Gauss-Hermite cubature, so that the UWB range
factors can use non-Gaussian likelihoods (skew-Laplace, Student-t, Cauchy). It is compared against
MAP batch estimators built on `navlie` (asymmetric-Cauchy robust loss, and a 3-component GMM likelihood).
Pure Python (numpy/scipy), CPU only.

## Build / install

```bash
pip install -e .        # upstream; note pyproject pulls pymocap via git+ssh (private) and ROS bag tools
```
Only `numpy scipy pandas scikit-learn matplotlib seaborn PyYAML navlie pymlg` (+ `scikit-sparse` for one test)
are needed for the estimators; `pymocap`, `bagpy`, `rosbags` are only used by `data/real/plot_*.py`
to export the raw bags.

## Run

All scripts use paths relative to the repo root (`./config`, `./data`).
- `python examples/multi_localization.py` — MAP-Cauchy / MAP-GMM / ESGVI on one of the 10 real
  "multi" trajectories (`TRIAL_NUM` in `config/multi_localization.yaml`); prints RMSE / aNEES table.
- `python examples/cluttered_localization.py` — single cluttered trajectory.
- `python data/sim/generate_sim_data.py`, `examples/se2_sim_localization.py`, `examples/mc_trials/` — simulation.
- `examples/plot_results.py`, `examples/plot_multi_results.py` — figures from `data/results/`.
- Tests: `pytest tests` (see Docker notes for known failures).

## Architecture

- `src/gvi_ws/graph/esgvi.py` — `ESGVI` factor-graph solver (Newton-like updates of mean and
  information, sparse covariance blocks, backtracking line search).
- `src/gvi_ws/graph/factors.py` — `PriorFactor`, `ProcessFactor`, `MeasurementFactor`: expectations of
  the factor losses via cubature over the marginal of the involved states.
- `src/gvi_ws/graph/losses.py` — Gaussian, Student-t, Cauchy, skew-Laplace, asymmetric-Cauchy losses.
- `src/gvi_ws/graph/construct_esgvi.py` — builds an ESGVI graph from inputs/measurements or warm-starts
  it from a solved navlie MAP `Problem` (`esgvi_from_map`).
- `src/gvi_ws/util/map_batch.py` — navlie MAP problems (`construct_planar_map`, `construct_gmm_map`).
- `src/gvi_ws/util/cubatures.py` — Gauss-Hermite / unscented / spherical / Student-t cubature rules.
- `data/real/multi/exported_data_{0..9}.pkl` + `uwb_data.pkl` (fitted noise params); bundled results in
  `data/results/{multi,cluttered,se2_sim,monte_carlo}`.

## Docker (replication)

Files: `Dockerfile`, `.dockerignore`, `docker/run_demo.sh`, `docker/run_trial.py`,
`docker/compare_results.py`, `docker/jax_shim.py`.

```bash
docker build --progress=plain -t osrr/decargroup__gvi_ws:demo .
docker run --rm --name osrr_gvi_ws osrr/decargroup__gvi_ws:demo                 # tests + trials 1 and 5
docker run --rm --name osrr_gvi_ws -e TRIALS="0 1 2" osrr/decargroup__gvi_ws:demo
docker run --rm --name osrr_gvi_ws osrr/decargroup__gvi_ws:demo python docker/compare_results.py --bundled-only
```
- `python:3.11-slim`, pinned pyproject versions, navlie@79c4646 / pymlg@8e6dc5e, scikit-sparse built
  against libsuitesparse. pymocap/bag tools not installed.
- `run_trial.py` copies the config into a scratch dir (sets `TRIAL_NUM`, `EXPORT_DATA`), symlinks
  `data/real`, and runs `examples/multi_localization.py` with `plt.show` disabled.
- `compare_results.py` computes per-trial position RMSE (per-axis as the example prints it, and Euclidean
  as in paper Eq. 27), heading RMSE and aNEES for re-run and bundled results.
- Test quirks: `tests/test_esgvi_graph.py` imports `jax_compute_sparse_inverse`, which is commented out
  upstream -> `jax_shim` pytest plugin aliases it; `test_build_graph(end_time)` needs an argument and is
  run directly; `test_mlg_proc_factor` (2x2 covariance for a 3-dof state) and `test_mlg_prior_proc_factor`
  (atol=1e-7 on 5e4-scale matrices) fail upstream and are reported as known failures.
- navlie main renamed `plot_poses(line_color=...)` to `kwargs_line`; the example crashes in the ESGVI
  plotting step (before export). `run_trial.py` wraps `nav.plot_poses` to translate the keyword.
- Runtime (CPU, 16 cores): one 100 s trial takes ~25 min alone (ESGVI dominates); three trials in
  parallel took ~60 min. Re-run MAP-Cauchy/ESGVI match the bundled results; MAP-GMM RMSE matches but its
  aNEES is higher (covariance with current navlie).

<!-- osrr-prebuilt-image -->
- Prebuilt image (instead of building): the fork's GitHub Actions workflow (`.github/workflows/osrr-docker.yml`)
  builds this Dockerfile on every push to `osrr-replication` and publishes it as a public package (linux/amd64):
  `docker pull ghcr.io/opensourceroboticsrepos/decargroup__gvi_ws:demo`
  `docker tag ghcr.io/opensourceroboticsrepos/decargroup__gvi_ws:demo osrr/decargroup__gvi_ws:demo`
  then use the same `docker run` command as above. The demo itself still runs locally (data/GPU as noted above).
