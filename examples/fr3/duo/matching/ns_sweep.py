"""Nullspace stiffness / damping sweep for RCS's OSC (sim, joint-fit plant), osc_sysid_plan.md §2.6.

tau += N (kp (q_ns - q) - kd dq), N RCS's dynamically consistent projector, q_ns the duo home.
Candidates: the current v1 (kp 1, kd 0) and kp in {5, 10, 20, 40} with kd = 2 sqrt(kp) (the form of
libfranka's / franka_ros' cartesian impedance example), plus kd variants at kp 10.
Scored per arm, base (home, side) and trajectory, through osc_suite's prediction path:
  excursion  peak |q - q_init| during the trajectory: mostly the task's own joint motion, NOT drift
  self    |q_end - q_init| after the trajectory's 2 s hold back at the anchor: the self-motion
  spread  per base: max |q_end - median q_end| over its trajectories, i.e. how much the final
          configuration depends on what the arm did before (history dependence), the target
  to_ns   |q_end - q_ns|: where the posture term pulls (at side the base itself is 0.36 rad from q_ns)
  track   RMS TCP tracking error pos / rot: must not get worse (N should keep the task untouched)
  dq      peak joint speed / limit;  jerk  RMS of the joint acceleration change (oscillation check)
  clear   min clearance along the path

    python ns_sweep.py  -> reports/ns_sweep.json
"""

from __future__ import annotations

import json
import multiprocessing as mp

import numpy as np

from backends import Checker
from config import DT, dq_limit_ratio, q_home
from metrics import REPORT_DIR
from osc_hold import base_poses
from osc_runner import rot_err
from osc_suite import _predict_base, offsets

CANDS = [(1.0, 0.0), (5.0, 2 * 5 ** 0.5), (10.0, 2 * 10 ** 0.5), (20.0, 2 * 20 ** 0.5), (40.0, 2 * 40 ** 0.5),
         (10.0, 2.0), (10.0, 12.0), (1.0, 2.0)]
TRAJS = ["ft_chirp_low_x0.5", "ft_chirp_low_x1", "ft_multiband_x0.5", "ft_chirp_high_x0.5",
         "pos_y_sines", "pos_chirp", "rot_x_steps_s", "pos_x_steps_s"]
BASES = ["home", "side"]


def job(args):
    arm, b, qb, kp, kd = args
    ocfg = {"nullspace_kp": kp, "nullspace_kd": kd}
    _, rows, rec = _predict_base((arm, b, qb, TRAJS, ocfg))
    chk = Checker(arm)
    out = {}
    for n in TRAJS:
        name = f"{b}_{n}"
        tr = [x for x in rows if x["phase"] == f"{name}/traj"]
        q = np.array([x["q"] for x in tr])
        dq = np.array([x["dq"] for x in tr])
        ep = [np.linalg.norm(x["T_target"][:3, 3] - x["O_T_TCP"][:3, 3]) for x in tr]
        er = [np.linalg.norm(rot_err(x["T_target"][:3, :3], x["O_T_TCP"][:3, :3])) for x in tr]
        q0 = rec[name]["q_init"]
        out[n] = {"excursion": float(np.abs(q - q0).max()),
                  "self": float(np.abs(q[-1] - q0).max()), "self_vec": (q[-1] - q0).tolist(), "q_end": q[-1].tolist(),
                  "to_ns": float(np.abs(q[-1] - q_home(arm)).max()),
                  "drift": float(np.abs(q - q0).max()),
                  "drift_joint": int(np.abs(q - rec[name]["q_init"]).max(0).argmax() + 1),
                  "track_pos_mm": float(np.sqrt(np.mean(np.square(ep))) * 1e3),
                  "track_rot_mrad": float(np.sqrt(np.mean(np.square(er))) * 1e3),
                  "dq_ratio": float(max(np.abs(dq_limit_ratio(a, v)).max() for a, v in zip(q, dq))),
                  "jerk": float(np.sqrt(np.mean(np.diff(dq, 2, axis=0) ** 2)) / DT ** 2),
                  "clear_cm": float(min(chk.clearance(x)[0] for x in q[::2]) * 100)}
    chk.close()
    qe = np.array([out[n]["q_end"] for n in TRAJS])
    out["_base"] = {"spread": float(np.abs(qe - np.median(qe, 0)).max()),
                    "spread_joint": int(np.abs(qe - np.median(qe, 0)).max(0).argmax() + 1),
                    "q_init_to_ns": float(np.abs(rec[f"{b}_{TRAJS[0]}"]["q_init"] - q_home(arm)).max())}
    return arm, b, kp, kd, out


def main():
    jobs = []
    for arm in ("right", "left"):
        bases = base_poses(arm, BASES)
        jobs += [(arm, b, bases[b], kp, kd) for b in BASES for kp, kd in CANDS]
    with mp.get_context("spawn").Pool(14) as pool:
        res = pool.map(job, jobs)
    table = {}
    for arm, b, kp, kd, out in res:
        table.setdefault(f"kp {kp:g} kd {kd:.1f}", {})[f"{arm}/{b}"] = out
    cols = ("right/home", "right/side", "left/home", "left/side")
    print("per base: spread of end configurations across trajectories [rad] (history dependence) | worst self-motion "
          "| TCP tracking RMS mean pos mm / rot mrad over the suite trajectories")
    print(f"{'candidate':16s} " + "  ".join(f"{k:>30s}" for k in cols))
    for c, t in table.items():
        cells = []
        for k in cols:
            v = t[k]
            suite = [v[n] for n in TRAJS if not n.startswith("ft_")]
            cells.append(f"{v['_base']['spread']:5.3f}(J{v['_base']['spread_joint']}) {max(v[n]['self'] for n in TRAJS):5.3f} "
                         f"{np.mean([x['track_pos_mm'] for x in suite]):5.2f} {np.mean([x['track_rot_mrad'] for x in suite]):5.1f}")
        print(f"{c:16s} " + "  ".join(f"{x:>30s}" for x in cells))
    print("\nself-motion per trajectory |q_end - q_init| [rad], right/home right/side left/home left/side:")
    for c, t in table.items():
        print(f"{c:16s} " + "  ".join(f"{n[:14]}:" + "/".join(f"{t[k][n]['self']:.3f}" for k in cols) for n in TRAJS))
    (REPORT_DIR / "ns_sweep.json").write_text(json.dumps({"candidates": CANDS, "trajectories": TRAJS, "table": table}, indent=1))
    print(f"-> {REPORT_DIR / 'ns_sweep.json'}")


if __name__ == "__main__":
    main()
