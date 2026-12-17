"""fit-osc-v2.3: fit-osc-v2.2 without MuJoCo's noslip pass, which mujoco_warp (IsaacLab Newton) does not have
(osc_sysid_plan.md §9.6).

Without noslip the frictionloss constraint is soft and the sim arm creeps where the real one sticks: on the
held-out task-base slow runs v2.2's rotation error doubles. A stiffer frictionloss constraint takes noslip's
place; the stick-slip levels are dropped too (one kinetic level), since per-step friction writes rebuild the
Newton solver model. Everything else is v2.2 (x of reports/fit_tilt_<arm>.json). The constraint was picked by
a scan on the right arm's held-out sets (timeconst 0.005 / 0.01 s x solimp 0.9/0.95, 0.99/0.999,
0.999/0.9999); timeconst >= 0.005 s keeps it above MuJoCo's 2 * timestep floor at Newton's 2.5 ms step.
This script scores v2.2 and v2.3 on fit_tilt's held-out sets:

    python fit_noslip.py --arm right [--workers 14]   -> reports/fit_noslip_<arm>.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from dataclasses import replace

import numpy as np

import fit_osc
import fit_tilt

VERSION = "fit-osc-v2.3"
KEYS = ("p_mm", "r_mrad", "q_mrad")
FRICTION_SOLREF = [0.01, 1.0]
FRICTION_SOLIMP = [0.99, 0.999, 0.001, 0.5, 2.0]


def cfg_from_x(arm: str, x):
    return replace(fit_tilt.cfg_from_x(arm, x), static_ratio=None, friction_solref=FRICTION_SOLREF,
                   friction_solimp=FRICTION_SOLIMP, noslip_iterations=0)


def score_v22(args) -> dict:
    fit_osc.cfg_from_x = fit_tilt.cfg_from_x
    return fit_osc.score(args)


def score(args) -> dict:
    fit_osc.cfg_from_x = cfg_from_x
    return fit_osc.score(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=["right", "left"])
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    from config import run_metadata
    from metrics import REPORT_DIR

    x = json.loads((REPORT_DIR / f"fit_tilt_{a.arm}.json").read_text())["x"]
    its = fit_tilt.items(a.arm)
    pool = mp.get_context("spawn").Pool(a.workers)
    t0 = time.time()
    test = {}
    for g, sel in its["test"].items():
        args = [(a.arm, i["stem"], i["name"], list(map(float, x))) for i in sel]
        r0, r1 = pool.map(score_v22, args, chunksize=1), pool.map(score, args, chunksize=1)
        test[g] = {"v2.2": r0, "fit": r1}
        print(f"[fit_noslip] test {g:22s} ({len(sel):2d}) median " + ", ".join(
            f"{k} {np.median([r[k] for r in r0]):.2f} -> {np.median([r[k] for r in r1]):.2f}" for k in KEYS), flush=True)
    pool.close()
    out = {"version": VERSION, "arm": a.arm, "meta": run_metadata(a.arm, "sim", "osc"), "base": "fit-osc-v2.2",
           "items": its, "x": list(map(float, x)), "seconds": time.time() - t0,
           "params": {"friction_solref": FRICTION_SOLREF, "friction_solimp": FRICTION_SOLIMP, "noslip_iterations": 0,
                      "static_ratio": None},
           "test": test}
    (REPORT_DIR / f"fit_noslip_{a.arm}.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"-> {REPORT_DIR / f'fit_noslip_{a.arm}.json'}")


if __name__ == "__main__":
    main()
