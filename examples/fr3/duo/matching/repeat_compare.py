"""Repeat passes (osc_sysid_plan.md §5.1): run-to-run scatter of the real arm and validation of fit-osc-v1.

For every trajectory run in each of the 3 v2 passes (pass 1 = the fit data, passes 2-3 = held out):
  * real-vs-real: TCP position / orientation / joint RMSE between each pair of passes (ticks of the
    trajectory phase aligned from its start), i.e. the floor no model can beat;
  * real-vs-sim: the same replay score fit_osc.py uses, for stiction-v2 (x = 0) and fit-osc-v1.

    python repeat_compare.py [--workers 14]   -> reports/repeat_compare.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from fit_osc import DATA, LOGS, score

PASSES = {
    "right": {1: DATA["right"]["suite"] + DATA["right"]["taper"],
              2: ["osc_suite_20261215-183352_real_right", "osc_suite_20261215-183629_real_right"],
              3: ["osc_suite_20261215-190055_real_right", "osc_suite_20261215-190455_real_right"]},
    "left": {1: DATA["left"]["suite"] + DATA["left"]["taper"],
             2: ["osc_suite_20261215-193019_real_left", "osc_suite_20261215-193440_real_left"],
             3: ["osc_suite_20261215-195648_real_left", "osc_suite_20261215-200620_real_left",
                 "osc_suite_20261215-201046_real_left"]},
}


def index(arm):
    """{pass: {trajectory name: stem}}; a later log of the same pass wins (resumes)."""
    out = {}
    for p, stems in PASSES[arm].items():
        out[p] = {}
        for st in stems:
            for n in json.loads((LOGS / f"{st}_meta.json").read_text())["complete"]:
                out[p][n] = st
    return out


def real_track(stem, name):
    from osc_compare import load_log
    rows, _ = load_log(LOGS / stem)
    sel = [r for r in rows if str(r["phase"]) == f"{name}/traj"]
    return np.array([r["O_T_TCP"] for r in sel]), np.array([r["q"] for r in sel])


def rr(a, b):
    from osc_runner import rot_err
    (Ta, qa), (Tb, qb) = a, b
    n = min(len(Ta), len(Tb))
    ms = lambda d: float(np.sqrt(np.mean(np.sum(np.square(d), axis=1))))
    return {"p_mm": ms(Ta[:n, :3, 3] - Tb[:n, :3, 3]) * 1e3,
            "r_mrad": ms([rot_err(Ta[i, :3, :3], Tb[i, :3, :3]) for i in range(n)]) * 1e3,
            "q_mrad": ms(qa[:n] - qb[:n]) * 1e3, "n": n, "dn": abs(len(Ta) - len(Tb))}


def kind(name):
    if "ft_taper2" in name:
        return "taper2"
    return "test" if any(f"_{f}" in name for f in ("steps_l", "multi")) else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    from metrics import REPORT_DIR
    out = {}
    pool = mp.get_context("spawn").Pool(a.workers)
    for arm in PASSES:
        idx = index(arm)
        names = sorted(set.intersection(*(set(v) for v in idx.values())))
        xfit = json.loads((REPORT_DIR / f"fit_osc_{arm}.json").read_text())["x"]
        jobs = [(arm, idx[p][n], n, x) for p in idx for n in names for x in ([0.0] * 9, xfit)]
        print(f"[repeat] {arm}: {len(names)} trajectories in all 3 passes, {len(jobs)} replays", flush=True)
        res = pool.map(score, jobs, chunksize=1)
        sim = {}
        for (_, st, n, x), r in zip(jobs, res):
            p = next(p for p in idx if idx[p][n] == st)
            sim.setdefault(n, {})[f"{'fit' if any(x) else 'v2'}{p}"] = r
        tr = {}
        for n in names:
            trk = {p: real_track(idx[p][n], n) for p in idx}
            tr[n] = {f"{i}-{j}": rr(trk[i], trk[j]) for i, j in itertools.combinations(sorted(idx), 2)}
        out[arm] = {"names": names, "sim": sim, "real": tr}
    pool.close()
    (REPORT_DIR / "repeat_compare.json").write_text(json.dumps(out, indent=1))
    for arm, d in out.items():
        print(f"\n== {arm}  (median over trajectories; real-real = median of the 3 pass pairs)")
        print(f"{'group':8s} {'n':>3s} | {'real-real p/r/q':>19s} | {'v2 p1 / p2-3':>27s} | {'fit p1 / p2-3':>27s}")
        for g in ("train", "test", "taper2", "all"):
            ns = [n for n in d["names"] if g == "all" or kind(n) == g]
            med = lambda f: np.median([f(n) for n in ns])
            rrm = lambda k: med(lambda n: np.median([v[k] for v in d["real"][n].values()]))
            sm = lambda m, ps, k: med(lambda n: np.mean([d["sim"][n][f"{m}{p}"][k] for p in ps]))
            f3 = lambda m, ps: "/".join(f"{sm(m, ps, k):.1f}" for k in ("p_mm", "r_mrad", "q_mrad"))
            print(f"{g:8s} {len(ns):3d} | {'/'.join(f'{rrm(k):.1f}' for k in ('p_mm', 'r_mrad', 'q_mrad')):>19s} | "
                  f"{f3('v2', [1]):>12s} {f3('v2', [2, 3]):>14s} | {f3('fit', [1]):>12s} {f3('fit', [2, 3]):>14s}")
    print(f"-> {REPORT_DIR / 'repeat_compare.json'}")


if __name__ == "__main__":
    main()
