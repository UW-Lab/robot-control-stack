"""Per-arm fit on real RCS-OSC data, osc-20hz-v2 (osc_sysid_plan.md §5).

Why: the joint-space stiction fit (fit_stiction.py, stiction-v2) leaves three OSC-only gaps (§2.8 notes):
the wrist sticks under OSC at ~1-1.5 Nm commanded (J5 breakaway fitted at 0.66 Nm), the side-base
nullspace pull is larger in sim than real (J1/J3 low-speed friction), and the right arm attenuates
more than the sim at ~1.5 Hz.

Model: stiction-v2 (osc_cfg + stick-slip) with stick_vel = 5 mrad/s on every joint, and per arm
    x[0:7]  log multiplier on each joint's STATIC friction level (stiction-v2 static = ratio x kinetic)
    x[7]    log multiplier on the KINETIC friction of J4-J7
    x[8]    log multiplier on the armature of all 7 joints
Everything else (joint fit, torque rate limit, controller) stays fixed.

Data, v2 logs only, replayed exactly as osc_suite_compare does (each trajectory's own OSC segment from
the real joint state at osc_begin, the logged T_target stream, ocfg_from_meta):
    train = suite trajectories of the "train" split + ft_taper2 *_r1
    test  = suite "test" split (steps_l, multi) + ft_taper2 *_r0.5
Cost (train): mean over trajectories of (p/p0)^2 + (r/r0)^2 + (q/q0)^2, over the trajectory ticks, with
p = real-vs-sim TCP position RMSE, r = orientation RMSE, q = joint-vector RMSE (catches nullspace drift),
and p0/r0/q0 their means at the start point (so the start costs 3).

    python fit_osc.py --arm right [--maxfev 220] [--workers 7]   -> reports/fit_osc_<arm>.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

LOGS = Path(__file__).resolve().parent / "logs"
DATA = {
    "right": {"suite": ["osc_suite_20261215-010451_real_right", "osc_suite_20261215-012149_real_right",
                        "osc_suite_20261215-021756_real_right"],
              "taper": ["osc_suite_20261215-011501_real_right", "osc_suite_20261215-011819_real_right"]},
    "left": {"suite": ["osc_suite_20261215-013535_real_left", "osc_suite_20261215-015538_real_left"],
             "taper": ["osc_suite_20261215-013645_real_left", "osc_suite_20261215-015726_real_left"]},
}
STICK_VEL = 5e-3
VERSION = "fit-osc-v1"
NX = 9

_W: dict = {}  # per worker: logs and one backend per arm


def start_cfg(arm: str):
    from fit_stiction import stiction_cfg
    from sim_env import SimMatchConfig
    c = stiction_cfg(arm)
    return SimMatchConfig(**{**c.__dict__, "stick_vel": [STICK_VEL] * 7})


def cfg_from_x(arm: str, x) -> "object":
    from sim_env import SimMatchConfig
    c = start_cfg(arm)
    x = np.asarray(x, float)
    kin = np.array(c.frictionloss, float)
    stat = kin * np.array(c.static_ratio, float) * np.exp(x[:7])
    kin[3:] *= np.exp(x[7])
    arm_ = None if c.armature is None else list(np.array(c.armature, float) * np.exp(x[8]))
    return SimMatchConfig(**{**c.__dict__, "frictionloss": list(kin), "static_ratio": list(stat / kin), "armature": arm_})


def items(arm: str) -> list[dict]:
    """Every trajectory of the arm's v2 logs: (stem, name, split)."""
    out = []
    for kind, stems in DATA[arm].items():
        for st in stems:
            meta = json.loads((LOGS / f"{st}_meta.json").read_text())
            for n in meta["complete"]:
                if kind == "suite":
                    split = "test" if any(f"_{f}" in n for f in ("steps_l", "multi")) else "train"
                else:
                    split = "train" if n.endswith("_r1") else "test"
                out.append({"stem": st, "name": n, "split": split})
    return out


def _segment(stem: str, name: str):
    from osc_compare import load_log, osc_segments
    from osc import ocfg_from_meta
    if stem not in _W:
        rows, meta = load_log(LOGS / stem)
        _W[stem] = (rows, meta, osc_segments(rows), np.array([str(r["phase"]) for r in rows]), ocfg_from_meta(meta))
    rows, meta, segs, ph, ocfg = _W[stem]
    idx = np.where(ph == f"{name}/traj")[0]
    s, e = next((s, e) for s, e in segs if s <= idx[0] < e)
    return rows, s, e, idx, ocfg


def score(args) -> dict:
    """Real-vs-sim RMSEs of one trajectory for one parameter vector."""
    arm, stem, name, x = args
    from osc_runner import SimOSCRunnerBackend, rot_err
    rows, s, e, idx, ocfg = _segment(stem, name)
    cfg = cfg_from_x(arm, x)
    key = ("b", arm)
    if key not in _W:
        _W[key] = SimOSCRunnerBackend(arm, cfg, ocfg)
    b = _W[key]
    b.ocfg = ocfg
    b.set_params(cfg)
    b.reset(rows[s - 1]["q"])
    sim = {}
    for i in range(s, e):
        b.command_pose(rows[i]["T_target"])
        if i >= idx[0]:
            st = b.read()
            sim[i] = (st["O_T_TCP"], st["q"])
    dp = [rows[i]["O_T_TCP"][:3, 3] - sim[i][0][:3, 3] for i in idx]
    dr = [rot_err(rows[i]["O_T_TCP"][:3, :3], sim[i][0][:3, :3]) for i in idx]
    dq = [rows[i]["q"] - sim[i][1] for i in idx]
    ms = lambda a: float(np.sqrt(np.mean(np.sum(np.square(a), axis=1))))
    return {"stem": stem, "name": name, "p_mm": ms(dp) * 1e3, "r_mrad": ms(dr) * 1e3, "q_mrad": ms(dq) * 1e3}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=list(DATA))
    ap.add_argument("--maxfev", type=int, default=220)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--from-progress", action="store_true",
                    help="skip the search: take the best x of reports/fit_osc_<arm>_progress.json, then score and save")
    a = ap.parse_args()
    from fit import nelder_mead
    from metrics import REPORT_DIR

    its = items(a.arm)
    train = [i for i in its if i["split"] == "train"]
    test = [i for i in its if i["split"] == "test"]
    # longest first, for load balance
    train.sort(key=lambda i: ("taper" not in i["name"], "multi" not in i["name"]))
    print(f"[fit_osc] {a.arm}: {len(train)} train / {len(test)} test trajectories, {a.workers} workers", flush=True)
    pool = mp.get_context("spawn").Pool(a.workers)

    def run(x, sel):
        return pool.map(score, [(a.arm, i["stem"], i["name"], list(map(float, x))) for i in sel], chunksize=1)

    x0 = np.zeros(NX)
    t0 = time.time()
    if a.from_progress:
        prog = json.loads((REPORT_DIR / f"fit_osc_{a.arm}_progress.json").read_text())
        hist = prog["history"]
        b = min(hist, key=lambda r: r["cost"])
        x, fx, nfev, norm = np.array(b["x"]), b["cost"], len(hist), prog["norm"]
        print(f"[fit_osc] from progress: best of {nfev} evals, cost {fx:.4f}", flush=True)
        base_train = run(x0, train)
        return finish(a, pool, run, x0, x, fx, nfev, norm, hist, base_train, train, test, t0)
    base_train = run(x0, train)
    norm = {k: float(np.mean([r[k] for r in base_train])) for k in ("p_mm", "r_mrad", "q_mrad")}
    print(f"[fit_osc] start: {norm}  ({time.time() - t0:.0f} s / eval)", flush=True)
    hist = []

    def cost(x):
        res = run(x, train)
        c = float(np.mean([sum((r[k] / norm[k]) ** 2 for k in norm) for r in res]))
        hist.append({"cost": c, "x": list(map(float, x)), **{k: float(np.mean([r[k] for r in res])) for k in norm}})
        print(f"[fit_osc] {len(hist):3d}  cost {c:.4f}  p {hist[-1]['p_mm']:.3f} mm  r {hist[-1]['r_mrad']:.2f} mrad  "
              f"q {hist[-1]['q_mrad']:.2f} mrad  x {' '.join(f'{v:+.2f}' for v in x)}  ({time.time() - t0:.0f} s)", flush=True)
        (REPORT_DIR / f"fit_osc_{a.arm}_progress.json").write_text(json.dumps({"norm": norm, "history": hist}))
        return c

    steps = np.diag([0.5] * 7 + [0.4, 0.5])
    x, fx, nfev = nelder_mead(cost, np.vstack([x0] + [x0 + d for d in steps]), a.maxfev)
    return finish(a, pool, run, x0, x, fx, nfev, norm, hist, base_train, train, test, t0)


def finish(a, pool, run, x0, x, fx, nfev, norm, hist, base_train, train, test, t0):
    from config import run_metadata
    from metrics import REPORT_DIR
    best = cfg_from_x(a.arm, x)
    base_test, best_test = run(x0, test), run(x, test)
    best_train = run(x, train)
    pool.close()
    out = {"version": VERSION, "arm": a.arm, "meta": run_metadata(a.arm, "sim", "osc"), "data": DATA[a.arm], "stick_vel": STICK_VEL,
           "x": list(map(float, x)), "cost": fx, "nfev": int(nfev), "seconds": time.time() - t0, "norm": norm,
           "params": {"frictionloss_kinetic": best.frictionloss, "static_ratio": best.static_ratio,
                      "static_level": list(np.array(best.frictionloss) * np.array(best.static_ratio)),
                      "armature": best.armature},
           "train": {"start": base_train, "fit": best_train}, "test": {"start": base_test, "fit": best_test},
           "history": hist}
    (REPORT_DIR / f"fit_osc_{a.arm}.json").write_text(json.dumps(out, indent=1))
    for lab, s0, s1 in (("train", base_train, best_train), ("test", base_test, best_test)):
        m = lambda L, k: np.median([r[k] for r in L])
        print(f"[fit_osc] {lab}: median p {m(s0, 'p_mm'):.2f} -> {m(s1, 'p_mm'):.2f} mm, r {m(s0, 'r_mrad'):.1f} -> "
              f"{m(s1, 'r_mrad'):.1f} mrad, q {m(s0, 'q_mrad'):.1f} -> {m(s1, 'q_mrad'):.1f} mrad")
    print(f"-> {REPORT_DIR / f'fit_osc_{a.arm}.json'}")


def fit_osc_cfg(arm: str):
    """The fitted model (reports/fit_osc_<arm>.json) as a SimMatchConfig, for replays and the Isaac targets."""
    from metrics import REPORT_DIR
    return cfg_from_x(arm, json.loads((REPORT_DIR / f"fit_osc_{arm}.json").read_text())["x"])


if __name__ == "__main__":
    main()
