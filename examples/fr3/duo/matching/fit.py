"""§7: fit the sim to the real arm with MuJoCo's existing knobs.

Fixed, not fitted: the real controller's Kp/Kd (known exactly, set in software) and its 50 ms target
ramp (SimMatchConfig.interp). Fitted per joint j, on joint j's TRAIN trajectories (step a=0.05, chirp,
ramp; repetition 0, open-loop replay from its measured start state):
    frictionloss_j [Nm], damping_j [Nm s/rad], armature_j [kg m^2], bias_j [Nm]
Cost: mean over those trajectories of the mean squared error of q_j [mrad^2].
Nelder-Mead in (log f, log b, log a, bias), one process per joint. Held-out trajectories (0.2 rad
steps, multi-joint test) are never seen by the fit; metrics.py baseline scores them.

    python fit.py joints [--arm right] [--maxfev 250]   -> reports/fit_<arm>.json
    python fit.py lag                                   -> reports/fit_lag.json (§9c.1: torque rate-limit lag,
                                                           on top of fit_<arm>.json, scored on the 0.5 rad steps)
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time

import numpy as np

from config import REAL, run_metadata
from metrics import REPORT_DIR, load_real, simulate
from backends import SimBackend
from sim_env import SimMatchConfig

FIT_VERSION = "fit-v1"


def nelder_mead(f, simplex: np.ndarray, maxfev: int, fatol: float = 1e-3, xatol: float = 1e-3):
    """Standard Nelder-Mead (reflect 1, expand 2, contract 0.5, shrink 0.5). Returns (x, f(x), nfev)."""
    S = np.array(simplex, dtype=float)
    F = np.array([f(x) for x in S])
    nfev = len(S)
    while nfev < maxfev:
        o = np.argsort(F)
        S, F = S[o], F[o]
        if F[-1] - F[0] <= fatol and np.abs(S[1:] - S[0]).max() <= xatol:
            break
        c = S[:-1].mean(0)
        xr = c + (c - S[-1]); fr = f(xr); nfev += 1
        if fr < F[0]:
            xe = c + 2 * (c - S[-1]); fe = f(xe); nfev += 1
            S[-1], F[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < F[-2]:
            S[-1], F[-1] = xr, fr
        else:
            xc = c + 0.5 * ((xr if fr < F[-1] else S[-1]) - c); fc = f(xc); nfev += 1
            if fc < min(fr, F[-1]):
                S[-1], F[-1] = xc, fc
            else:
                S[1:] = S[0] + 0.5 * (S[1:] - S[0])
                F[1:] = [f(x) for x in S[1:]]; nfev += len(S) - 1
    i = int(np.argmin(F))
    return S[i], float(F[i]), nfev
MJCF = {"frictionloss": [1.137] * 4 + [0.763, 0.44, 0.248], "damping": [0.21] * 7, "armature": [0.195] * 4 + [0.074] * 3}
BASE = dict(kp=REAL["kp"], kv=REAL["kd"], interp=True)


def base_cfg(params: dict | None = None) -> SimMatchConfig:
    p = {**MJCF, "bias": [0.0] * 7, **(params or {})}
    return SimMatchConfig(**BASE, **p)


def train_names(j: int) -> list[str]:
    return [f"step_j{j + 1}_a0.05", f"chirp_j{j + 1}", f"ramp_j{j + 1}"]


def unpack(x, j, p0):
    p = {k: list(v) for k, v in p0.items()}
    p["frictionloss"][j] = float(np.exp(x[0]))
    p["damping"][j] = float(np.exp(x[1]))
    p["armature"][j] = float(np.exp(x[2]))
    p["bias"][j] = float(x[3])
    return p


def fit_joint(args) -> dict:
    arm, j, maxfev = args
    names = train_names(j)
    real = load_real(arm, names)
    runs = [(real[n][0]["q_target"], real[n][0]["q_start"], real[n][0]["q"][:, j]) for n in names]
    p0 = {**MJCF, "bias": [0.0] * 7}
    b = SimBackend(arm, base_cfg(p0))
    hist = []

    def cost(x):
        cfg = base_cfg(unpack(x, j, p0))
        b.set_params(cfg)
        mse = [np.mean((simulate(arm, cfg, qt, qs, b)["q"][:, j] - qr) ** 2) * 1e6 for qt, qs, qr in runs]
        c = float(np.mean(mse))
        hist.append((c, *[float(v) for v in x]))
        return c

    x0 = np.array([np.log(p0["frictionloss"][j]), np.log(p0["damping"][j]), np.log(p0["armature"][j]), 0.0])
    simplex = np.vstack([x0] + [x0 + d for d in np.diag([0.5, 1.0, 0.5, 0.3])])
    t = time.time()
    c0 = cost(x0)
    x, fx, nfev = nelder_mead(cost, simplex, maxfev)
    b.stop()
    p = unpack(x, j, p0)
    out = {"joint": j + 1, "train": names, "rmse0_mrad": float(np.sqrt(c0)), "rmse_mrad": float(np.sqrt(fx)),
           "nfev": int(nfev), "seconds": time.time() - t,
           "params": {k: p[k][j] for k in ("frictionloss", "damping", "armature", "bias")},
           "history": hist}
    print(f"J{j + 1}: train RMSE {out['rmse0_mrad']:.2f} -> {out['rmse_mrad']:.2f} mrad, {out['params']}, "
          f"{out['nfev']} evals, {out['seconds']:.0f} s", flush=True)
    return out


# ---------------------------------------------------------------- §9c.1: torque rate limit lag
LAG_CALIB = [f"step_j{j}_a0.5" for j in (1, 2, 3, 4)]
LAG_CHECK = LAG_CALIB + ["step_j5_a0.35", "step_j6_a0.25", "step_j7_a0.35"]
LAG_CANDIDATES = [{"tau_lag": k, "tau_rate": 1000.0} for k in range(6)] + \
                 [{"tau_lag": 0, "tau_rate": r} for r in (250.0, 300.0, 350.0, 400.0, 500.0, 700.0)]


def fitted_cfg(arm: str, **torque) -> SimMatchConfig:
    """fit_<arm>.json (§7 joint parameters); with torque kwargs, the torque-level controller on top."""
    fit = json.loads((REPORT_DIR / f"fit_{arm}.json").read_text())
    c = SimMatchConfig(**fit["fixed"], **fit["params"])
    if torque:
        c = SimMatchConfig(**{**c.__dict__, "torque_ctrl": True, "torque_limit": REAL["torque_limit"], **torque})
    return c


def lag_scores(args) -> dict:
    """Moving-joint MSE [mrad^2] per (trajectory, rep) for one candidate on one arm."""
    arm, cand = args
    real = load_real(arm, LAG_CHECK)
    cfg = fitted_cfg(arm, **cand)
    b = SimBackend(arm, cfg)
    out = {}
    for n in LAG_CHECK:
        j = int(n.split("_j")[1][0]) - 1
        for r in real.get(n, []):
            q = simulate(arm, cfg, r["q_target"], r["q_start"], b)["q"][:, j]
            out[f"{n}/{r['rep']}"] = float(np.mean((q - r["q"][:, j]) ** 2) * 1e6)
    b.stop()
    return {"arm": arm, "cand": cand, "mse": out}


def lag_main():
    jobs = [(arm, c) for arm in ("right", "left") for c in LAG_CANDIDATES]
    with mp.get_context("spawn").Pool(min(12, len(jobs))) as pool:
        res = pool.map(lag_scores, jobs)

    def key(c):
        return f"lag {c['tau_lag']} / {c['tau_rate']:.0f} Nm/s"

    def rmse(r, names, reps):
        v = [m for k, m in r["mse"].items() if k.split("/")[0] in names and int(k.split("/")[1]) in reps]
        return float(np.sqrt(np.mean(v))) if v else float("nan")

    table = {}
    for r in res:
        t = table.setdefault(key(r["cand"]), {"cand": r["cand"]})
        t[r["arm"]] = {"calib_rep0": rmse(r, LAG_CALIB, {0}), "calib_rep12": rmse(r, LAG_CALIB, {1, 2}),
                       "wrist_all": rmse(r, LAG_CHECK[4:], {0, 1, 2}),
                       "per_traj": {n: rmse(r, [n], {0, 1, 2}) for n in LAG_CHECK}}
    for t in table.values():
        t["both_calib_rep0"] = float(np.sqrt(np.mean([t[a]["calib_rep0"] ** 2 for a in ("right", "left")])))
    print(f"{'candidate':22s} {'right r0':>9s} {'right r12':>9s} {'left r0':>8s} {'left r12':>9s} {'both r0':>8s} {'wrist R/L':>12s}   (RMSE mrad, J1-4 0.5 rad steps)")
    for k, t in table.items():
        print(f"{k:22s} {t['right']['calib_rep0']:9.2f} {t['right']['calib_rep12']:9.2f} {t['left']['calib_rep0']:8.2f} "
              f"{t['left']['calib_rep12']:9.2f} {t['both_calib_rep0']:8.2f} {t['right']['wrist_all']:6.2f}/{t['left']['wrist_all']:5.2f}")
    best = {a: min(table.values(), key=lambda t: t[a]["calib_rep0"]) for a in ("right", "left")}
    best["both"] = min(table.values(), key=lambda t: t["both_calib_rep0"])
    for a, t in best.items():
        print(f"best on {a:5s} rep 0: {key(t['cand'])}")
    for a, o in (("right", "left"), ("left", "right")):
        print(f"cross-arm: chosen on {a}, scored on {o} (all reps): {key(best[a]['cand'])} -> "
              f"{rmse(next(r for r in res if r['arm'] == o and r['cand'] == best[a]['cand']), LAG_CALIB, {0, 1, 2}):.2f} mrad "
              f"(lag 0: {rmse(next(r for r in res if r['arm'] == o and r['cand'] == LAG_CANDIDATES[0]), LAG_CALIB, {0, 1, 2}):.2f})")
    REPORT_DIR.mkdir(exist_ok=True)
    out = {"fit_version": FIT_VERSION + "+lag", "meta": run_metadata("both", "fit-lag"), "calib": LAG_CALIB, "check": LAG_CHECK,
           "table": table, "best": {a: t["cand"] for a, t in best.items()}}
    (REPORT_DIR / "fit_lag.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["joints", "lag"])
    ap.add_argument("--arm", default="right")
    ap.add_argument("--maxfev", type=int, default=250)
    args = ap.parse_args()
    if args.cmd == "lag":
        return lag_main()
    with mp.get_context("spawn").Pool(7) as pool:
        res = pool.map(fit_joint, [(args.arm, j, args.maxfev) for j in range(7)])
    params = {k: [r["params"][k] for r in res] for k in ("frictionloss", "damping", "armature", "bias")}
    REPORT_DIR.mkdir(exist_ok=True)
    out = {"fit_version": FIT_VERSION, "meta": run_metadata(args.arm, "fit"), "fixed": {**BASE}, "start": MJCF,
           "params": params, "per_joint": res}
    (REPORT_DIR / f"fit_{args.arm}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(params, indent=1))


if __name__ == "__main__":
    main()
