"""Second per-arm OSC fit, aimed at fast motion (osc_sysid_plan.md §5.2): fit-osc-v2.

Why: after fit-osc-v1 (friction) the taper2 runs (~0.4 m/s, up to 1.5 Hz) still miss by ~21 mrad joint RMSE,
2-4x the real pass-to-pass scatter (§5.1). Per joint and chirp window the sim LEADS the real arm by
10-25 ms on some joints (right J1/J3/J5/J7, left J2/J4) and ~0 on the others, with gains ~0.85-1.05:
a per-joint inertia / damping mismatch, not a transport delay. With Kp 150 the closed loop sits near
2 Hz, so plant inertia the controller does not model (rotor armature) moves the 1.5 Hz phase.

Model: fit-osc-v1 (friction unchanged), plus
    x[0:7]   additive armature per joint, 0.02 kg m^2 per unit (clipped at 0)
    x[7:14]  additive viscous damping per joint, 0.5 Nm s/rad per unit (clipped at 0)
    x[14]    log multiplier on the torque rate limit (300 Nm/s)

Data (taper2 = ft_taper2_f0.6_v0.5_r{1,0.5} at home/fwd/side):
    train  taper2 of passes 1-2 (12)  +  slow guard: every 3rd train-split suite trajectory of pass 1 (14)
    test   pass 3, everything (69: 63 slow + 6 taper2), never seen by either fit
Cost: mean over taper2 of sum (m/m0)^2 + mean over the guard of sum (m/m0)^2, m = p, r, q RMSE and m0
their start (fit-osc-v1) means per group, so the start costs 6.

    python fit_osc2.py --arm right [--maxfev 450] [--workers 7]   -> reports/fit_osc2_<arm>.json
    python fit_osc2.py --arm right --fixed-rate                    -> reports/fit_osc21_<arm>.json

fit-osc-v2.1 (--fixed-rate, §5.2): the rate limit stays at 300 Nm/s (v2 left it unidentified) and x has 14
entries; the simplex starts from the v2 armature/damping (clipped values mapped back), unit-0.5 steps.
Costs stay normalised by fit-osc-v1, and "start" in the report is still fit-osc-v1.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time

import numpy as np

import fit_osc
from fit_osc import LOGS
from repeat_compare import PASSES, index, kind

VERSION = "fit-osc-v2"
NX = 15
TAGS = {False: ("fit-osc-v2", "fit_osc2"), True: ("fit-osc-v2.1", "fit_osc21")}
ARM_UNIT, DAMP_UNIT = 0.02, 0.5
KEYS = ("p_mm", "r_mrad", "q_mrad")
_V1 = fit_osc.cfg_from_x  # the fit-osc-v1 parameterisation (fit_osc.score is pointed at ours below)
_X1: dict = {}


def base_cfg(arm: str):
    """fit-osc-v1 of the arm."""
    if arm not in _X1:
        from metrics import REPORT_DIR
        _X1[arm] = json.loads((REPORT_DIR / f"fit_osc_{arm}.json").read_text())["x"]
    return _V1(arm, _X1[arm])


def cfg_from_x(arm: str, x):
    from sim_env import SimMatchConfig
    c = base_cfg(arm)
    x = np.asarray(x, float)
    arm_ = np.maximum(0.0, np.array(c.armature, float) + ARM_UNIT * x[:7])
    damp = np.maximum(0.0, np.array(c.damping, float) + DAMP_UNIT * x[7:14])
    return SimMatchConfig(**{**c.__dict__, "armature": list(arm_), "damping": list(damp),
                             "tau_rate": float(c.tau_rate * np.exp(x[14] if len(x) > 14 else 0.0))})


def score(args) -> dict:
    """fit_osc.score with this module's parameterisation."""
    fit_osc.cfg_from_x = cfg_from_x
    return fit_osc.score(args)


def items(arm: str) -> dict:
    idx = index(arm)
    common = sorted(set.intersection(*(set(v) for v in idx.values())))
    taper = [{"stem": idx[p][n], "name": n} for p in (1, 2) for n in common if kind(n) == "taper2"]
    slow = [n for n in common if kind(n) == "train"]
    guard = [{"stem": idx[1][n], "name": n} for n in slow[::3]]
    test = [{"stem": idx[3][n], "name": n, "kind": kind(n)} for n in common]
    return {"taper": taper, "guard": guard, "test": test}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=list(PASSES))
    ap.add_argument("--maxfev", type=int, default=450)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--fixed-rate", action="store_true", help="fit-osc-v2.1: keep tau_rate at 300 Nm/s, warm start from v2")
    a = ap.parse_args()
    from config import run_metadata
    from fit import nelder_mead
    from metrics import REPORT_DIR

    its = items(a.arm)
    train = its["taper"] + its["guard"]
    ntap = len(its["taper"])
    print(f"[fit_osc2] {a.arm}: train {ntap} taper2 + {len(its['guard'])} guard, test {len(its['test'])}, "
          f"{a.workers} workers", flush=True)
    pool = mp.get_context("spawn").Pool(a.workers)

    def run(x, sel):
        return pool.map(score, [(a.arm, i["stem"], i["name"], list(map(float, x))) for i in sel], chunksize=1)

    def group_means(res):
        return {g: {k: float(np.mean([r[k] for r in rs])) for k in KEYS}
                for g, rs in (("taper", res[:ntap]), ("guard", res[ntap:]))}

    version, tag = TAGS[a.fixed_rate]
    nx = 14 if a.fixed_rate else NX
    x0 = np.zeros(nx)  # fit-osc-v1: the cost normalisation and the report's "start"
    t0 = time.time()
    start = run(x0, train)
    norm = group_means(start)
    print(f"[fit_osc2] start {norm}  ({time.time() - t0:.0f} s / eval)", flush=True)
    hist = []

    def cost(x):
        res = run(x, train)
        c = sum(float(np.mean([sum((r[k] / norm[g][k]) ** 2 for k in KEYS) for r in rs]))
                for g, rs in (("taper", res[:ntap]), ("guard", res[ntap:])))
        gm = group_means(res)
        hist.append({"cost": c, "x": list(map(float, x)), **gm})
        print(f"[fit_osc2] {len(hist):3d} cost {c:.4f}  taper p/r/q {gm['taper']['p_mm']:.2f}/{gm['taper']['r_mrad']:.1f}/"
              f"{gm['taper']['q_mrad']:.1f}  guard {gm['guard']['p_mm']:.2f}/{gm['guard']['r_mrad']:.1f}/"
              f"{gm['guard']['q_mrad']:.1f}  x {' '.join(f'{v:+.2f}' for v in x)}  ({time.time() - t0:.0f} s)", flush=True)
        (REPORT_DIR / f"{tag}_{a.arm}_progress.json").write_text(json.dumps({"norm": norm, "history": hist}))
        return c

    if a.fixed_rate:
        b0, v2 = base_cfg(a.arm), fit_osc2_cfg(a.arm)
        xw = np.concatenate([(np.array(v2.armature) - np.array(b0.armature)) / ARM_UNIT,
                             (np.array(v2.damping) - np.array(b0.damping)) / DAMP_UNIT])
        print(f"[fit_osc2] warm start from fit-osc-v2: x {' '.join(f'{v:+.2f}' for v in xw)}", flush=True)
        simplex = np.vstack([xw] + [xw + 0.5 * e for e in np.eye(nx)])
    else:
        simplex = np.vstack([x0] + list(np.eye(nx)))
    x, fx, nfev = nelder_mead(cost, simplex, a.maxfev)
    best = cfg_from_x(a.arm, x)
    best_train = run(x, train)
    test0, test1 = run(x0, its["test"]), run(x, its["test"])
    pool.close()
    for r, i in zip(test0 + test1, its["test"] * 2):
        r["kind"] = i["kind"]
    out = {"version": version, "arm": a.arm, "meta": run_metadata(a.arm, "sim", "osc"), "base": fit_osc.VERSION,
           "items": its, "x": list(map(float, x)), "cost": fx, "nfev": int(nfev), "seconds": time.time() - t0,
           "norm": norm, "params": {"armature": best.armature, "damping": best.damping, "tau_rate": best.tau_rate},
           "train": {"start": start, "fit": best_train},
           "test": {"start": test0, "fit": test1}, "history": hist}
    (REPORT_DIR / f"{tag}_{a.arm}.json").write_text(json.dumps(out, indent=1))
    for g in ("taper2", "train", "test"):
        s0 = [r for r in test0 if r["kind"] == g]
        s1 = [r for r in test1 if r["kind"] == g]
        print(f"[fit_osc2] pass-3 {g:6s} ({len(s0)}): median " + ", ".join(
            f"{k} {np.median([r[k] for r in s0]):.2f} -> {np.median([r[k] for r in s1]):.2f}" for k in KEYS))
    print(f"-> {REPORT_DIR / f'{tag}_{a.arm}.json'}")


def fit_osc2_cfg(arm: str):
    """The fitted model (reports/fit_osc2_<arm>.json) as a SimMatchConfig."""
    from metrics import REPORT_DIR
    return cfg_from_x(arm, json.loads((REPORT_DIR / f"fit_osc2_{arm}.json").read_text())["x"])


def fit_osc21_cfg(arm: str):
    """fit-osc-v2.1 (reports/fit_osc21_<arm>.json, tau_rate fixed) as a SimMatchConfig."""
    from metrics import REPORT_DIR
    return cfg_from_x(arm, json.loads((REPORT_DIR / f"fit_osc21_{arm}.json").read_text())["x"])


if __name__ == "__main__":
    main()
