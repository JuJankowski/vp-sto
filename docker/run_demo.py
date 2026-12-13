#!/usr/bin/env python3
"""Headless VP-STO demo: runs the repository's own example notebooks and checks the results.

Each notebook in examples/ is converted to a plain Python script (IPython magics such as
%autoreload are dropped; the MP4 animation cell of 2D_predictive_sampling.ipynb is skipped
because it only renders a video) and run with runpy in a temporary directory, with the
non-interactive Agg matplotlib backend. The variables the notebook leaves behind are then
checked against what the paper's method guarantees:

  * 7-DoF time-optimal point-to-point motion (README example): limits respected, endpoints met,
    duration compared to the analytic bang-bang lower bound.
  * 2D_collision_avoidance_set_final_position: collision-free, goal reached, vel/acc limits;
    DEMO_TRIALS runs (CMA-ES is stochastic; it can end in a local minimum), PASS if >= 50%
    succeed. The success rate is printed.
  * 2D_collision_avoidance_optimize_final_position: same, final x on the target line.
  * 2D_manipulator_collision_avoidance: joint-space trajectory collision-free.
  * 2D_biased_sampling: 9 batches of 1000 sampled trajectories; goal error shrinks with Q,
    distance to the via-point prior shrinks with P.
  * 2D_predictive_sampling (MPC among 10 random moving obstacles, 30 s), MPC_EPISODES seeds:
    PASS if at least half of the episodes are collision-free and at least half reach the goal
    (< 2 cm). The obstacles are fast and bounce, and collisions are only a soft cost in the
    notebook's controller, so not every episode is expected to succeed.

Prints one line per check and finally `[demo] RESULT: PASS|FAIL` (exit code 0|1).
Environment: VPSTO_EXAMPLES [<repo>/examples], DEMO_SEED [0], DEMO_TRIALS [10], MPC_EPISODES [10],
DEMO_OUT [temporary dir]
(figures of every notebook are saved there as PNG).
"""
import json
import os
import runpy
import sys
import tempfile
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import cma  # noqa: E402
from vpsto.vpsto import VPSTO, VPSTOOptions  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.environ.get("VPSTO_EXAMPLES", os.path.join(os.path.dirname(HERE), "examples"))
SEED = int(os.environ.get("DEMO_SEED", "0"))
OUT = os.environ.get("DEMO_OUT") or tempfile.mkdtemp(prefix="vpsto_demo_")
os.makedirs(OUT, exist_ok=True)

results = []
_cma_seed = [SEED + 1]
_CMAEvolutionStrategy = cma.CMAEvolutionStrategy


def _seeded_cmaes(x0, sigma0, inopts=None):
    """vpsto does not pass a seed to CMA-ES, which then seeds itself from the clock.
    Inject the current demo seed (> 0) so that every run of the demo is reproducible."""
    opts = dict(inopts or {})
    opts.setdefault("seed", _cma_seed[0])
    return _CMAEvolutionStrategy(x0, sigma0, opts)


cma.CMAEvolutionStrategy = _seeded_cmaes


def check(name, ok, detail):
    results.append(bool(ok))
    print(f"[demo] {'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)


def notebook_to_script(nb_name, skip_markers=()):
    """Write the code cells of a notebook to a .py file and return its path."""
    with open(os.path.join(EXAMPLES, nb_name), encoding="utf-8") as f:
        nb = json.load(f)
    chunks = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if any(m in src for m in skip_markers):
            continue
        lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("%", "!"))]
        chunks.append("\n".join(lines))
    path = os.path.join(OUT, os.path.splitext(nb_name)[0] + ".py")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(chunks) + "\n")
    return path


def run_notebook(nb_name, skip_markers=(), seed=None):
    script = notebook_to_script(nb_name, skip_markers)
    np.random.seed(SEED if seed is None else seed)
    _cma_seed[0] = (SEED if seed is None else seed) + 1
    cwd = os.getcwd()
    os.chdir(OUT)
    t0 = time.time()
    try:
        g = runpy.run_path(script, run_name="__main__")
    finally:
        os.chdir(cwd)
    dt = time.time() - t0
    stem = os.path.splitext(nb_name)[0]
    if seed is not None:
        stem += f"_seed{seed}"
    for k, num in enumerate(plt.get_fignums()):
        plt.figure(num).savefig(os.path.join(OUT, f"{stem}_{k}.png"), dpi=80)
    plt.close("all")
    print(f"\n[demo] ran {nb_name} in {dt:.1f} s", flush=True)
    return g


def within_limits(vel, acc, vel_lim, acc_lim, tol=1e-2):
    """Limits are enforced at the N_eval evaluation points; allow 1% overshoot in between."""
    vmax = np.max(np.abs(vel), axis=0)
    amax = np.max(np.abs(acc), axis=0)
    ok = np.all(vmax <= np.asarray(vel_lim) * (1 + tol)) and np.all(amax <= np.asarray(acc_lim) * (1 + tol))
    return ok, vmax, amax


def demo_7dof():
    """README example (written for the current API): time-optimal 7-DoF point-to-point motion."""
    np.random.seed(SEED)
    _cma_seed[0] = SEED + 1
    opt = VPSTOOptions(ndof=7)
    opt.vel_lim = np.array([1., 1., 1., 1., 0.5, 0.5, 0.5])
    opt.acc_lim = np.array([15., 7.5, 10., 12.5, 15., 20., 20.])
    opt.verbose = True
    q0, qT = np.zeros(7), np.ones(7)
    t0 = time.time()
    sol = VPSTO(opt).minimize(lambda c: c["T"], q0, qT=qT, dqT=np.zeros(7))
    dt = time.time() - t0
    t = np.linspace(0, sol.T_best, int(sol.T_best * 1000))
    pos, vel, acc = sol.get_posvelacc(t)
    ok_lim, vmax, amax = within_limits(vel, acc, opt.vel_lim, opt.acc_lim)
    d = np.abs(qT - q0)
    t_lb = np.max(np.where(d > opt.vel_lim**2 / opt.acc_lim,
                           d / opt.vel_lim + opt.vel_lim / opt.acc_lim,
                           2 * np.sqrt(d / opt.acc_lim)))
    end_err = max(np.max(np.abs(pos[0] - q0)), np.max(np.abs(pos[-1] - qT)), np.max(np.abs(vel[-1])))
    check("7dof_time_optimal", ok_lim and end_err < 1e-3 and sol.T_best >= t_lb - 1e-6,
          f"T={sol.T_best:.3f} s (bang-bang lower bound {t_lb:.3f} s, ratio {sol.T_best / t_lb:.3f}); "
          f"max|dq|/lim={np.max(vmax / opt.vel_lim):.3f}, max|ddq|/lim={np.max(amax / opt.acc_lim):.3f}; "
          f"endpoint err={end_err:.1e}; {dt:.1f} s")


def eval_2d_collision(g, fixed_goal):
    """Check one solution of a 2D_collision_avoidance_* notebook; returns (ok, summary)."""
    pos, vel, acc, env, sol, opt = g["pos"], g["vel"], g["acc"], g["env"], g["sol"], g["opt"]
    # Collision length of the 1000-point final trajectory; the notebook's loss checks N_eval=100
    # points, so a sub-millimetre corner cut between two of them is tolerated.
    coll = env.getTrajDist(pos)
    ok_lim, vmax, amax = within_limits(vel, acc, opt.vel_lim, opt.acc_lim)
    inside = np.all(pos >= g["q_min"] - 1e-9) and np.all(pos <= g["q_max"] + 1e-9)
    if fixed_goal:
        goal_err = max(np.linalg.norm(pos[-1] - g["qd"]), np.linalg.norm(vel[-1]))
        goal_ok = goal_err < 1e-6
    else:
        goal_err = abs(pos[-1, 0] - g["xd"])
        goal_ok = goal_err < g["tolerance"]
    ok = bool(coll < 1e-3 and ok_lim and inside and goal_ok)
    return ok, dict(T=sol.T_best, loss=sol.c_best, coll=coll, vmax=vmax.max(), amax=amax.max(),
                    goal_err=goal_err, end=pos[-1])


def demo_2d_collision(nb_name, fixed_goal):
    """Run a 2D collision-avoidance notebook DEMO_TRIALS times (CMA-ES seeds DEMO_SEED+1 ...)."""
    n = int(os.environ.get("DEMO_TRIALS", "10"))
    oks, infos = [], []
    for k in range(n):
        ok, info = eval_2d_collision(run_notebook(nb_name, seed=SEED + 1 + k), fixed_goal)
        oks.append(ok)
        infos.append(info)
        print(f"[demo]   trial {k}: {'ok' if ok else 'FAILED'} T={info['T']:.3f} s loss={info['loss']:.3f} "
              f"end=({info['end'][0]:.4f}, {info['end'][1]:.4f}) goal err={info['goal_err']:.1e} "
              f"collision length={info['coll']:.1e} max|v|={info['vmax']:.5f} max|a|={info['amax']:.4f}",
              flush=True)
    t_ok = [i["T"] for i, o in zip(infos, oks) if o]
    t_txt = f"T of successful runs {np.min(t_ok):.3f}-{np.max(t_ok):.3f} s (median {np.median(t_ok):.3f})" \
        if t_ok else "no successful run"
    check(os.path.splitext(nb_name)[0], sum(oks) >= 0.5 * n,
          f"{sum(oks)}/{n} trials collision-free, within vel/acc limits and workspace, "
          f"{'goal reached' if fixed_goal else 'final x on target line'}; {t_txt}; "
          f"max collision length {max(i['coll'] for i in infos):.1e} m")


def demo_set_final():
    demo_2d_collision("2D_collision_avoidance_set_final_position.ipynb", fixed_goal=True)


def demo_opt_final():
    demo_2d_collision("2D_collision_avoidance_optimize_final_position.ipynb", fixed_goal=False)


def demo_manipulator():
    g = run_notebook("2D_manipulator_collision_avoidance.ipynb")
    sol, q_via_opt = g["sol"], g["q_via_opt"]
    colliding = g["isViaCollision"](q_via_opt)
    free_frac = float(np.mean(g["q_via_collision"]))
    init_coll = g["isViaCollision"](g["q_init"])
    check("2D_manipulator_collision_avoidance", (not colliding) and sol.c_best < 1e3,
          f"via-point {np.round(q_via_opt, 3)} -> trajectory collision-free={not colliding} "
          f"(straight-line init collision-free={not init_coll}); T={sol.T_best:.3f} s, "
          f"loss={sol.c_best:.3f}; {100 * free_frac:.1f}% of via-point grid collision-free; "
          f"{len(sol.loss_list)} CMA-ES iterations logged")


def demo_biased():
    g = run_notebook("2D_biased_sampling.ipynb")
    q_list, t_list = g["Q_list"], g["T_list"]
    shapes = {np.shape(q) for q in q_list}
    finite = all(np.all(np.isfinite(q)) for q in q_list) and all(np.all(np.isfinite(t)) for t in t_list)
    starts = max(np.max(np.abs(q[:, 0] - g["q0"])) for q in q_list)
    # The goal is a soft penalty Q (not enforced): the end-point spread must shrink as Q grows.
    end_med = [float(np.median(np.linalg.norm(q[:, -1] - g["qf"], axis=-1))) for q in q_list]
    by_q = [np.mean(end_med[3 * i:3 * i + 3]) for i in range(3)]
    # Via-point prior P: with Q=0 the median closest approach to via_prior shrinks as P grows.
    near = [float(np.median(np.min(np.linalg.norm(q_list[j] - g["via_prior"], axis=-1), axis=1)))
            for j in range(3)]
    check("2D_biased_sampling",
          finite and starts < 1e-6 and len(q_list) == 9 and by_q[0] > by_q[1] > by_q[2] and near[0] > near[2],
          f"{len(q_list)} batches (N_via=20) shapes {shapes}, T in [{min(t.min() for t in t_list):.2f}, "
          f"{max(t.max() for t in t_list):.2f}] s; median goal error for Q=0/5e2/1e6: "
          f"{by_q[0]:.3f}/{by_q[1]:.3f}/{by_q[2]:.4f}; median distance to via prior for P=0/5e2/1e6 "
          f"(Q=0): {near[0]:.3f}/{near[1]:.3f}/{near[2]:.3f}")


def demo_mpc():
    """MPC episodes with random moving obstacles: one per seed DEMO_SEED .. DEMO_SEED+MPC_EPISODES-1."""
    n_ep = int(os.environ.get("MPC_EPISODES", "10"))
    n_free, n_reached, clear_all = 0, 0, []
    for ep in range(n_ep):
        g = run_notebook("2D_predictive_sampling.ipynb", skip_markers=("FuncAnimation",), seed=SEED + ep)
        q_sim, obstacles, qg = g["q_sim"], g["obstacles"], g["qg"]
        rr = g["robot_radius"]
        dists = []
        for obs in obstacles:
            hist = np.array(obs.history[1:len(q_sim) + 1])
            dists.append(np.linalg.norm(hist - q_sim, axis=1) - obs.radius - rr)
        min_clear = float(np.min(dists))
        n_coll = int(np.sum(np.min(dists, axis=0) < 0))
        goal_err = np.linalg.norm(q_sim - qg, axis=1)
        reached = np.nonzero(goal_err < 0.02)[0]
        t_reach = (reached[0] + 1) * g["dt_control"] if len(reached) else float("nan")
        n_free += min_clear > 0
        n_reached += len(reached) > 0
        clear_all.append(min_clear)
        print(f"[demo]   MPC episode seed {SEED + ep}: {len(q_sim)} steps x {g['N_candidates']} candidates, "
              f"{len(obstacles)} moving obstacles; goal (<2 cm) reached at t={t_reach:.2f} s "
              f"(min err {goal_err.min():.4f} m); min clearance {min_clear:.3f} m, "
              f"{n_coll} steps in contact", flush=True)
    check("2D_predictive_sampling_mpc", n_free >= n_ep / 2 and n_reached >= n_ep / 2,
          f"{n_ep} episodes of 30 s: {n_free}/{n_ep} collision-free (min clearance {min(clear_all):.3f} m), "
          f"goal reached in {n_reached}/{n_ep}")


def main():
    print(f"[demo] VP-STO examples from {EXAMPLES}, seed {SEED}, outputs in {OUT}", flush=True)
    for fn in (demo_7dof, demo_set_final, demo_opt_final, demo_manipulator, demo_biased, demo_mpc):
        try:
            fn()
        except Exception as e:  # report and continue with the other examples
            check(fn.__name__, False, f"{type(e).__name__}: {e}")
    n_ok = sum(results)
    print(f"[demo] {n_ok}/{len(results)} checks passed; figures in {OUT}")
    print(f"[demo] RESULT: {'PASS' if n_ok == len(results) else 'FAIL'}")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
