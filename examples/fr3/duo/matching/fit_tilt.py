"""fit-osc-v2.2: gravity-direction error instead of (part of) the constant bias torque (osc_sysid_plan.md §9.4).

Why: at the task bases fit-osc-v2.1 misses by 3-10x the real-vs-real floor, because the constant joint-fit bias
(J1/J3) pushes the sim elbow; zeroing it fixes the task bases and breaks home. A gravity-direction error (Desk's
mount angles vs the true mount; the calibrated right base is 1.4 deg off CAD) gives a pose-dependent torque of
that size. Model on top of fit-osc-v2.1 (armature, damping, friction unchanged):
    x = [tilt about world x, tilt about world y (deg), d_bias J1..J4 (Nm)]   (SimMatchConfig.grav_tilt, .bias)
Data:
    train  home/fwd/side: taper2 of passes 1-2 + every 3rd slow train-split trajectory of pass 1 (as fit_osc2)
           task bases:    ft_taper2 *_r1 at *_hi + every 2nd slow train-split trajectory at low_center/low_twist
    test   home/fwd/side pass 3 (everything); task bases: ft_taper2 *_r0.5, slow test split, the other slow train
Cost: sum over the 4 groups of mean sum_k (m_k / m0_k)^2, m0 = fit-osc-v2.1's group means.

    python fit_tilt.py --arm right [--maxfev 120] [--workers 14]   -> reports/fit_tilt_<arm>.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from dataclasses import replace

import numpy as np

import fit_osc
import fit_osc2
from taskbase_compare import base_of, find_logs, split
from fit_osc import LOGS

VERSION = "fit-osc-v2.2"
KEYS = ("p_mm", "r_mrad", "q_mrad")
NX = 6
BIAS_UNIT = 0.1  # Nm per x unit
_X21: dict = {}


def cfg_from_x(arm: str, x):
    from metrics import REPORT_DIR
    if arm not in _X21:
        _X21[arm] = json.loads((REPORT_DIR / f"fit_osc21_{arm}.json").read_text())["x"]
    c = fit_osc2.cfg_from_x(arm, _X21[arm])
    x = np.asarray(x, float)
    b = np.array(c.bias, float)
    b[:4] += BIAS_UNIT * x[2:6]
    return replace(c, grav_tilt=list(np.radians(x[:2])), bias=list(b))


def score(args) -> dict:
    fit_osc.cfg_from_x = cfg_from_x
    return fit_osc.score(args)


def items(arm: str) -> dict:
    home = fit_osc2.items(arm)
    runs: dict[str, str] = {}
    for stem in find_logs(arm, ["low_center", "low_twist", "low_center_hi", "low_twist_hi"]):
        for n in json.loads((LOGS / f"{stem}_meta.json").read_text())["complete"]:
            runs.setdefault(n, stem)  # first run of each
    tb = sorted(runs)
    tap = [n for n in tb if split(n) == "taper2"]
    slow_tr = [n for n in tb if split(n) == "train"]
    it = lambda ns: [{"stem": runs[n], "name": n} for n in ns]  # noqa: E731
    return {
        "train": {"home_taper": home["taper"], "home_guard": home["guard"],
                  "task_taper": it([n for n in tap if n.endswith("_r1")]), "task_slow": it(slow_tr[::2])},
        "test": {"home_pass3": home["test"],
                 "task_taper": it([n for n in tap if n.endswith("_r0.5")]),
                 "task_slow_test": it([n for n in tb if split(n) == "test"]), "task_slow_train_other": it(slow_tr[1::2])},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=["right", "left"])
    ap.add_argument("--maxfev", type=int, default=120)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    from config import run_metadata
    from fit import nelder_mead
    from metrics import REPORT_DIR

    its = items(a.arm)
    groups = list(its["train"])
    flat = [(g, i) for g in groups for i in its["train"][g]]
    print(f"[fit_tilt] {a.arm}: train " + ", ".join(f"{g} {len(its['train'][g])}" for g in groups) + f", {a.workers} workers", flush=True)
    pool = mp.get_context("spawn").Pool(a.workers)

    def run(x, sel):
        return pool.map(score, [(a.arm, i["stem"], i["name"], list(map(float, x))) for i in sel], chunksize=1)

    def by_group(res):
        out = {g: [] for g in groups}
        for (g, _), r in zip(flat, res):
            out[g].append(r)
        return out

    def means(res):
        return {g: {k: float(np.mean([r[k] for r in rs])) for k in KEYS} for g, rs in by_group(res).items()}

    x0 = np.zeros(NX)
    t0 = time.time()
    start = run(x0, [i for _, i in flat])
    norm = means(start)
    print(f"[fit_tilt] start (v2.1) {json.dumps({g: {k: round(v, 2) for k, v in d.items()} for g, d in norm.items()})}  "
          f"({time.time() - t0:.0f} s / eval)", flush=True)
    hist = []

    def cost(x):
        res = run(x, [i for _, i in flat])
        c = sum(float(np.mean([sum((r[k] / norm[g][k]) ** 2 for k in KEYS) for r in rs])) for g, rs in by_group(res).items())
        gm = means(res)
        hist.append({"cost": c, "x": list(map(float, x)), **gm})
        print(f"[fit_tilt] {len(hist):3d} cost {c:.3f}  " + "  ".join(f"{g} q {gm[g]['q_mrad']:.1f}" for g in groups)
              + f"  x {' '.join(f'{v:+.2f}' for v in x)}  ({time.time() - t0:.0f} s)", flush=True)
        (REPORT_DIR / f"fit_tilt_{a.arm}_progress.json").write_text(json.dumps({"norm": norm, "history": hist}))
        return c

    # simplex: 1 deg of tilt, 0.1 Nm of bias per step
    x, fx, nfev = nelder_mead(cost, np.vstack([x0] + list(np.eye(NX))), a.maxfev)
    test = {}
    for g, sel in its["test"].items():
        r0, r1 = run(x0, sel), run(x, sel)
        test[g] = {"v2.1": r0, "fit": r1}
        print(f"[fit_tilt] test {g:22s} ({len(sel):2d}) median " + ", ".join(
            f"{k} {np.median([r[k] for r in r0]):.2f} -> {np.median([r[k] for r in r1]):.2f}" for k in KEYS), flush=True)
        if g == "home_pass3":
            for kd in ("taper2", "train", "test"):
                s0 = [r for r, i in zip(r0, sel) if i["kind"] == kd]
                s1 = [r for r, i in zip(r1, sel) if i["kind"] == kd]
                print(f"[fit_tilt]   pass-3 {kd:6s} ({len(s0)}): " + ", ".join(
                    f"{k} {np.median([r[k] for r in s0]):.2f} -> {np.median([r[k] for r in s1]):.2f}" for k in KEYS), flush=True)
    pool.close()
    best = cfg_from_x(a.arm, x)
    out = {"version": VERSION, "arm": a.arm, "meta": run_metadata(a.arm, "sim", "osc"), "base": "fit-osc-v2.1",
           "items": its, "x": list(map(float, x)), "cost": fx, "nfev": int(nfev), "seconds": time.time() - t0,
           "norm": norm, "params": {"grav_tilt_deg": list(map(float, x[:2])), "bias": best.bias},
           "train_start": start, "test": test, "history": hist}
    (REPORT_DIR / f"fit_tilt_{a.arm}.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"[fit_tilt] x {' '.join(f'{v:+.3f}' for v in x)}  tilt {x[0]:+.2f} / {x[1]:+.2f} deg  bias {np.round(best.bias, 3)}")
    print(f"-> {REPORT_DIR / f'fit_tilt_{a.arm}.json'}")


if __name__ == "__main__":
    main()
