"""Stick-slip friction on top of the joint fit (osc_sysid_plan.md §3): per joint, a static friction level
(static_ratio x kinetic) while |dq| < stick_vel, the kinetic level while moving (sim_env.SimMatchConfig).

Fitted per joint j on joint j's TRAIN trajectories (step a=0.05, chirp, ramp; repetition 0), exactly like
fit.py, on the torque-level matched sim (fit_<arm>.json + the fit_lag rate limit): x = (log(ratio - 1),
log(stick_vel), log(kinetic / fit-v1 frictionloss)); damping, armature and bias stay at fit-v1.
Scored afterwards on every repetition of all of joint j's single-joint trajectories, including the
held-out 0.2 rad steps. The OSC holds are not used here: they are the independent test (osc_reps.py).

    python fit_stiction.py [--arms right left] [--maxfev 80]  -> reports/fit_stiction_v2.json (v1, ratio >= 1: fit_stiction.json)
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time

import numpy as np

from backends import SimBackend
from config import run_metadata
from fit import nelder_mead, train_names
from metrics import REPORT_DIR, load_real, simulate
from osc import osc_cfg
from sim_env import SimMatchConfig

VERSION = "stiction-v2"  # v2: ratio = exp(x0), free on both sides (v1: 1 + exp(x0) forced static >= kinetic)


def joint_names(j: int) -> list[str]:
    return [f"step_j{j + 1}_a0.05", f"step_j{j + 1}_a0.2", f"chirp_j{j + 1}", f"ramp_j{j + 1}"]


def cfg_with(base: SimMatchConfig, j: int, x) -> SimMatchConfig:
    ratio = [1.0] * 7
    vel = [1e-3] * 7
    fr = list(base.frictionloss)
    ratio[j] = float(np.exp(x[0]))
    vel[j] = float(np.exp(x[1]))
    fr[j] = fr[j] * float(np.exp(x[2]))
    return SimMatchConfig(**{**base.__dict__, "static_ratio": ratio, "stick_vel": vel, "frictionloss": fr})


def fit_joint(args) -> dict:
    arm, j, maxfev = args
    base = osc_cfg(arm)
    real = load_real(arm, joint_names(j))
    runs = [(real[n][0]["q_target"], real[n][0]["q_start"], real[n][0]["q"][:, j]) for n in train_names(j)]
    b = SimBackend(arm, base)

    def mse(cfg, rr):
        b.set_params(cfg)
        return [float(np.mean((simulate(arm, cfg, qt, qs, b)["q"][:, j] - qr) ** 2) * 1e6) for qt, qs, qr in rr]

    hist = []

    def cost(x):
        c = float(np.mean(mse(cfg_with(base, j, x), runs)))
        hist.append((c, *map(float, x)))
        return c

    t = time.time()
    c_base = float(np.mean(mse(base, runs)))
    x0 = np.array([0.0, np.log(5e-3), 0.0])  # ratio 1: starts at fit-v1
    x, fx, nfev = nelder_mead(cost, np.vstack([x0] + [x0 + d for d in np.diag([-0.7, 1.0, 0.2])]), maxfev)
    best = cfg_with(base, j, x)
    # score on every repetition of all of joint j's trajectories (train + held-out 0.2 rad steps)
    score = {}
    for n, reps in real.items():
        for r in reps:
            q0 = mse(base, [(r["q_target"], r["q_start"], r["q"][:, j])])[0]
            q1 = mse(best, [(r["q_target"], r["q_start"], r["q"][:, j])])[0]
            score[f"{n}/{r['rep']}"] = {"base": float(np.sqrt(q0)), "stiction": float(np.sqrt(q1))}
    b.stop()
    out = {"arm": arm, "joint": j + 1, "train_rmse_base": float(np.sqrt(c_base)), "train_rmse": float(np.sqrt(fx)),
           "static_ratio": best.static_ratio[j], "stick_vel": best.stick_vel[j],
           "kinetic": best.frictionloss[j], "kinetic_fit_v1": base.frictionloss[j],
           "nfev": int(nfev), "seconds": time.time() - t, "score": score, "history": hist}
    held = [v for k, v in score.items() if "_a0.2" in k]
    allv = list(score.values())
    print(f"{arm} J{j + 1}: train {out['train_rmse_base']:.2f} -> {out['train_rmse']:.2f} mrad | "
          f"held-out 0.2 rad steps {np.sqrt(np.mean([v['base'] ** 2 for v in held])):.2f} -> {np.sqrt(np.mean([v['stiction'] ** 2 for v in held])):.2f} | "
          f"all reps {np.sqrt(np.mean([v['base'] ** 2 for v in allv])):.2f} -> {np.sqrt(np.mean([v['stiction'] ** 2 for v in allv])):.2f} | "
          f"ratio {out['static_ratio']:.2f}, stick_vel {out['stick_vel'] * 1e3:.2f} mrad/s, kinetic {out['kinetic']:.3f} (v1 {out['kinetic_fit_v1']:.3f}) Nm, "
          f"{nfev} evals {out['seconds']:.0f} s", flush=True)
    return out


def stiction_cfg(arm: str, report: dict | None = None) -> SimMatchConfig:
    """osc_cfg(arm) with the fitted stick-slip parameters of every joint."""
    rep = report or json.loads((REPORT_DIR / "fit_stiction_v2.json").read_text())
    base = osc_cfg(arm)
    res = sorted([r for r in rep["per_joint"] if r["arm"] == arm], key=lambda r: r["joint"])
    return SimMatchConfig(**{**base.__dict__, "static_ratio": [r["static_ratio"] for r in res],
                             "stick_vel": [r["stick_vel"] for r in res], "frictionloss": [r["kinetic"] for r in res]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="*", default=["right", "left"])
    ap.add_argument("--maxfev", type=int, default=80)
    args = ap.parse_args()
    jobs = [(a, j, args.maxfev) for a in args.arms for j in range(7)]
    with mp.get_context("spawn").Pool(min(14, len(jobs))) as pool:
        res = pool.map(fit_joint, jobs)
    out = {"version": VERSION, "meta": run_metadata("both", "fit-stiction"), "per_joint": res}
    (REPORT_DIR / "fit_stiction_v2.json").write_text(json.dumps(out, indent=1))
    print(f"-> {REPORT_DIR / 'fit_stiction_v2.json'}")


if __name__ == "__main__":
    main()
