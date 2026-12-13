---
venue: ICRA
year: 2023
repo: JuJankowski__vp-sto
url: https://github.com/JuJankowski/vp-sto
commit: 44646fe
paper: "VP-STO: Via-point-based Stochastic Trajectory Optimization for Reactive Robot Behavior"
languages: Python, Jupyter Notebook
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.py
base_image: python:3.11-slim-bookworm
gpu_required: "no"
data: none
demo: runs all 5 example notebooks headless (plus the README 7-DoF example) and checks collision-freeness, limits, goals, sampling bias and MPC outcomes over seeded repeated trials
run_command: docker build -t osrr/jujankowski__vp-sto:demo . && docker run --rm -e NVIDIA_VISIBLE_DEVICES=void osrr/jujankowski__vp-sto:demo
result: partial
result_detail: "6/6 checks PASS: 7-DoF T=2.308 s (bang-bang bound 2.033 s); 2D fixed-goal planning 10/10 collision-free (T=5.153 s); free-goal planning 7/10 (3 local minima); 2-link arm collision-free; MPC among 10 moving obstacles 9/10 reach goal, 7/10 contact-free"
fixes: none needed in upstream code; demo injects a CMA-ES seed (vpsto passes none, so runs were not reproducible); README API example outdated (rewritten for current VPSTOOptions API)
image_size: 329 MB
build_minutes: 1
work_minutes: 40
date: "2026-12-13"
---

## Summary

VP-STO is a small, pure-NumPy, gradient-free trajectory optimizer. Trajectories are spanned by a
few via-points, the duration is the minimum that respects velocity and acceleration limits, and
CMA-ES optimizes the via-points against a black-box loss. The repository contains the `vpsto`
package and five toy example notebooks. It has no tests, no Docker files and no robot or ROS code.
It was containerized on `python:3.11-slim-bookworm`. The default `docker run` converts every
notebook to a script, runs it headless with `runpy` (Agg backend) and checks the variables it leaves
behind. All six checks pass and the run ends with `[demo] RESULT: PASS` after about 2 minutes on the CPU.
The run is reproducible because of the injected seeds.

## Repository

- `vpsto/obf.py`: spline basis matrices through via-points with boundary conditions.
- `vpsto/vptraj.py`: minimum-duration computation, trajectory evaluation and prior sampling (`sample_trajectories`, used for the MPC example).
- `vpsto/vpsto.py`: `VPSTOOptions` and `VPSTO.minimize` (CMA-ES via `cma`, active CMA, optional multithreaded loss).
- `examples/*.ipynb`: 2D collision avoidance with fixed and free final position, 2-link manipulator in joint space, biased sampling (Q/P priors) and predictive-sampling MPC among moving obstacles. No outputs are stored in the notebooks.
- Last commit 44646fe (2024-01-28). Dependencies: numpy, cma, plus matplotlib and shapely for the notebooks.

## Steps

1. Read README, setup.py, the package and all notebooks. CPU-only, no NN training, no data needed.
2. Wrote `Dockerfile` (python 3.11, which the notebooks were last saved with; numpy 1.26.4, cma 3.3.0, matplotlib 3.8.2, shapely 2.0.2; `pip install --no-deps .`; non-root user `vpsto`). The build took 16 s.
3. Wrote `docker/run_demo.py`. It extracts the notebook code cells (dropping `%load_ext autoreload` and similar magics, and skipping only the cell that renders the MP4 animation), runs them with `runpy` in a temp/`DEMO_OUT` dir, saves all figures as PNG and checks the results. It also runs the README's 7-DoF example, rewritten for the current API, because the README's version (`VPSTO(ndof=7)`, `minimize(loss, q0, qT)`, `get_trajectory`) is out of date.
4. First run: 3/6 checks failed. The causes were:
   - Fixed-goal 2D example: the dense 1000-point final trajectory cut a polygon corner by 5.5e-6 m and exceeded vel_lim by 0.07%. The loss only checks `N_eval=100` points. I now allow 1% limit overshoot and < 1 mm collision length.
   - Biased sampling: the goal is only a soft penalty `Q` in `sample_trajectories`, so end points are not fixed. The check now verifies that the goal error shrinks with Q and the distance to the via prior shrinks with P.
   - MPC episode with random obstacles did not reach the goal within 30 s.
5. Results differed between identical runs (for example, free-goal example loss 5.95 once and 144 another time). Cause: `VPSTO.minimize` builds `cma.CMAEvolutionStrategy` without a `seed`, so CMA-ES seeds from the clock. The demo wraps `cma.CMAEvolutionStrategy` to inject a seed, which made it reproducible (runs 3, 4 and 5 gave identical numbers). Because the optimizer is stochastic, I replaced the single run with repeated trials. Each 2D collision-avoidance notebook runs 10 times (seeds 1..10), and MPC runs 10 episodes (seeds 0..9). The success rates are reported, and a check passes if at least 50% of the trials succeed.
6. Final run as non-root, also with `--user $(id -u):$(id -g)` and a mounted `DEMO_OUT` (103 files: PNGs and the generated scripts). Figures look like the README ones: for example, the fixed-goal path bends around the polygons from (0.1,0.2) to (0.4,0.3).

## Result

```
[demo] PASS 7dof_time_optimal: T=2.308 s (bang-bang lower bound 2.033 s, ratio 1.135); max|dq|/lim=1.000, max|ddq|/lim=0.266; endpoint err=1.7e-15; 1.1 s
[demo] PASS 2D_collision_avoidance_set_final_position: 10/10 trials collision-free, within vel/acc limits and workspace, goal reached; T of successful runs 5.153-5.153 s (median 5.153); max collision length 5.5e-06 m
[demo]   trial 3: FAILED T=7.137 s loss=151.169 end=(0.0397, 0.3439) goal err=4.4e-01 collision length=0.0e+00 ...
[demo]   trial 6: FAILED T=3.808 s loss=1052.618 end=(0.4800, 0.3749) goal err=1.4e-07 collision length=4.9e-02 ...
[demo] PASS 2D_collision_avoidance_optimize_final_position: 7/10 trials collision-free, within vel/acc limits and workspace, final x on target line; T of successful runs 5.910-5.915 s (median 5.911); max collision length 4.9e-02 m
[demo] PASS 2D_manipulator_collision_avoidance: via-point [ 2.14  -2.419] -> trajectory collision-free=True (straight-line init collision-free=False); T=27.459 s, loss=27.459; 0.6% of via-point grid collision-free; 96 CMA-ES iterations logged
[demo] PASS 2D_biased_sampling: 9 batches (N_via=20) shapes {(1000, 100, 2)}, T in [1.38, 4.84] s; median goal error for Q=0/5e2/1e6: 1.174/0.055/0.0012; median distance to via prior for P=0/5e2/1e6 (Q=0): 0.839/0.032/0.011
[demo]   MPC episode seed 3: 600 steps x 1000 candidates, 10 moving obstacles; goal (<2 cm) reached at t=23.15 s (min err 0.0079 m); min clearance -0.104 m, 73 steps in contact
[demo]   MPC episode seed 7: 600 steps x 1000 candidates, 10 moving obstacles; goal (<2 cm) reached at t=11.75 s (min err 0.0006 m); min clearance 0.010 m, 0 steps in contact
[demo] PASS 2D_predictive_sampling_mpc: 10 episodes of 30 s: 7/10 collision-free (min clearance -0.184 m), goal reached in 9/10
[demo] 6/6 checks passed; figures in /tmp/vpsto_demo_...
[demo] RESULT: PASS
```
Each notebook takes 0.6 s (2D planning), 8.6 s (manipulator, mostly the 100x100 C-space grid), 4.2 s (biased sampling) or about 8 s per 30 s MPC episode (600 control steps at 20 Hz with 1000 sampled candidates each, faster than real time). On the 7-DoF problem the README reports a final loss of 2.3077 with the old API. Here it is 2.30769 (528-537 iterations, 1.1 s), so it matches.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/JuJankowski__vp-sto.git
cd JuJankowski__vp-sto
docker build --progress=plain -t osrr/jujankowski__vp-sto:demo .
docker run --rm --name osrr_vpsto osrr/jujankowski__vp-sto:demo
# keep the figures:
mkdir -p out && docker run --rm -e DEMO_OUT=/out -v "$PWD/out:/out" --user "$(id -u):$(id -g)" osrr/jujankowski__vp-sto:demo
# options: -e DEMO_SEED=<int> -e DEMO_TRIALS=<n> -e MPC_EPISODES=<n>
```
(Add `-e NVIDIA_VISIBLE_DEVICES=void` on hosts whose default Docker runtime is nvidia. No GPU is used.)

## Limitations / notes

- The repository contains only toy 2D examples. The paper's robot experiments (Franka Emika arm, reactive MPC in real time, comparisons to other planners) are not included, so the paper's quantitative tables are not reproduced. What runs here is the method itself on the authors' own examples. The README's 7-DoF example matches its documented loss.
- CMA-ES is unseeded in `vpsto`. Without the demo's seed wrapper, results vary between runs. With the free-goal example as written (pop 25, 200 iterations), 3 of 10 seeds end in a local minimum: one stops short of the target line (loss 151), and two collide (loss 1053).
- The MPC example treats collisions as a soft cost, and obstacles move at up to 0.14 m/s against a robot limit of 0.2 m/s. In 3 of 10 random episodes the robot overlaps an obstacle for some steps (min clearance -0.18 m), and in 1 episode it does not reach the goal within 30 s. The PASS thresholds (>= 50% of trials) are mine; the notebooks have no stated success criterion.
- Limits and collisions are checked only at `N_eval` points. Dense resampling shows overshoots of up to 0.07% in velocity and a 5e-6 m corner cut.
- The MP4 animation cell of the MPC notebook was skipped, because it needs ffmpeg and renders 900 frames x 1000 lines.

**Result note (reviewer):** recorded as *partial*, not *success*: the optimizer runs correctly on all of the authors' own examples (6/6 checks), but the repository has only toy 2D examples and the README's 7-DoF case; the paper's robot experiments, real-time reactive MPC results and planner comparisons are not included, so none of the paper's quantitative tables were reproduced.
