"""Sim prediction of FrankaTwin's profiles (ft_profiles.py) under RCS's OSC at the deploy gains, per arm,
base and amplitude scale (osc_sysid_plan.md §2.5). No robot. Same prediction path as osc_suite.py
(joint transfer to the base, fresh OSC, 1 s anchor, trajectory), plus what the suite's gate does not show:
peak commanded torque (before the rate limit and the 87/12 Nm clamp) and how often each is active,
peak joint torque vs. the clamp, and the arm's actual peak speed / tracking error vs. the reference.

The plant is the joint fit (identified at <= 0.4 rad/s joint motion, effective torque rate 300 Nm/s):
these are extrapolations, and they are what the staged real runs will check first.

    python ft_predict.py [--arms right left] [--bases home fwd side]  -> reports/ft_predict.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from backends import Checker
from config import MIN_CLEARANCE_M, run_metadata
from metrics import REPORT_DIR
from osc_hold import base_poses
from config import DT
from osc_runner import CAP, rot_err
from osc_suite import FT_FAMILIES, GATES, offsets, plan, predict
from suite import CART_BASES

TAU_CLAMP = np.array([87.0] * 4 + [12.0] * 3)
# the caps the x0.5 FrankaTwin stage would need (1.5 x its worst v2 prediction, osc_sysid_plan.md): a candidate
# set for a decision, not in force
X05_CAPS = {"pos_err": 0.092, "rot_err": 0.335, "tcp_speed": 0.46, "dq_ratio": 0.59, "q_drift": 0.72}
COLLISION_NOMINAL = 10.0  # [Nm] RCS's default collision thresholds (set_default_robot_behavior: 20 acc / 10 nominal)


def summarize(arm: str, bases: dict, seq, pred: dict, rows_all: dict) -> dict:
    offs = offsets()
    out = {}
    for b, n in seq:
        name = f"{b}_{n}"
        tr = [x for x in rows_all[b] if x["phase"] == f"{name}/traj"]
        if not tr:  # aborted before its trajectory phase
            tr = [x for x in rows_all[b] if x["phase"].startswith(f"{name}/")] or [rows_all[b][-1]]
        tau = np.abs(np.array([x["tau_J_d"] for x in tr]))
        raw = np.array([x["tau_raw_peak"] for x in tr])
        info = offs[n][1]
        p = pred[name]
        T = [x["O_T_TCP"] for x in tr]
        w = [np.linalg.norm(rot_err(b2[:3, :3], a2[:3, :3])) / DT for a2, b2 in zip(T[:-1], T[1:])] or [0.0]
        dqs = np.array([x["dq"] for x in tr])
        out[name] = {
            "arm": arm, "base": b, "family": info["family"], "scale": info["scale"],
            "ref_peak_speed_m_s": info["ref_peak_speed_m_s"], "ref_peak_ang_rate_rad_s": info["ref_peak_ang_rate_rad_s"],
            **{f"pred_{k}": v for k, v in p["peaks"].items()},
            "min_clearance_m": p["min_clearance_m"], "gate_ok": p["ok"], "gate_why": p["why"],
            "tau_peak_Nm": tau.max(0).round(2).tolist(), "tau_peak_frac_clamp": float((tau / TAU_CLAMP).max()),
            "tau_raw_peak_Nm": raw.max(0).round(2).tolist(),
            "rate_limited_frac": float(np.mean([x["rate_lim_frac"] for x in tr])),
            "clamped_frac": float(np.mean([x["clamp_frac"] for x in tr])),
            "exceeds_caps": [k for k in CAP if p["peaks"][k] * 1.5 > CAP[k]],
            "exceeds_x05_caps": [k for k in CAP if p["peaks"][k] * 1.5 > X05_CAPS[k]],
            "pred_ang_rate": float(max(w)), "dq_rms": np.sqrt((dqs ** 2).mean(0)).round(3).tolist(),
            "ref_max_dp_m": info.get("ref_max_dp_m"), "band": info.get("band"), "v_ref": info.get("v_ref"),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="*", default=["right", "left"])
    ap.add_argument("--bases", nargs="*", default=list(CART_BASES), choices=list(CART_BASES))
    ap.add_argument("--families", nargs="*", default=list(FT_FAMILIES), choices=list(FT_FAMILIES))
    ap.add_argument("--out", default="ft_predict.json")
    ap.add_argument("--gate", choices=list(GATES), default="default")
    a = ap.parse_args()
    res = {}
    for arm in a.arms:
        print(f"[{arm}] checks")
        bases = base_poses(arm, a.bases)
        seq = plan(list(bases), a.families)
        pred, rows_all = predict(arm, bases, seq, gate=a.gate)
        res.update({f"{arm}/{k}": v for k, v in summarize(arm, bases, seq, pred, rows_all).items()})
    print(f"\n{'arm/base/profile':38s} {'ref v':>6s} {'v':>6s} {'w-err':>6s} {'p-err':>6s} {'dq':>5s} {'drift':>6s} "
          f"{'clear':>6s} {'tau/clamp':>9s} {'J5-7 raw':>17s} {'rate%':>6s} {'clamp%':>6s}  gate / caps")
    for k, r in res.items():
        print(f"{k:38s} {r['ref_peak_speed_m_s']:6.2f} {r['pred_tcp_speed']:6.3f} {r['pred_rot_err']:6.3f} "
              f"{r['pred_pos_err'] * 100:5.1f}c {r['pred_dq_ratio']:5.2f} {r['pred_q_drift']:6.3f} {r['min_clearance_m'] * 100:5.1f}c "
              f"{r['tau_peak_frac_clamp']:9.2f} {' '.join(f'{v:5.1f}' for v in r['tau_raw_peak_Nm'][4:])} "
              f"{r['rate_limited_frac'] * 100:6.1f} {r['clamped_frac'] * 100:6.1f}  "
              f"{'ok' if r['gate_ok'] else 'DROP: ' + '; '.join(r['gate_why'])}"
              f"{'' if not r['exceeds_caps'] else ' | over caps: ' + ','.join(r['exceeds_caps'])}")
    out = {"meta": run_metadata("both", "ft-predict", controller="osc"),
           "gate": {"name": a.gate, **GATES[a.gate], "min_clearance_m": MIN_CLEARANCE_M},
           "caps": CAP, "tau_clamp": TAU_CLAMP.tolist(), "results": res}
    print("\nper trajectory: actual peak TCP speed / angular rate, RMS joint speed J1..J7 [rad/s], gate (current) / x0.5 caps")
    for k, r in res.items():
        print(f"{k:38s} v {r['pred_tcp_speed']:.3f} w {r['pred_ang_rate']:.2f}  dq_rms {' '.join(f'{v:.3f}' for v in r['dq_rms'])}  "
              f"{'gate ok' if r['gate_ok'] else 'gate DROP'} / {'x0.5 caps ok' if not r['exceeds_x05_caps'] and r['min_clearance_m'] >= MIN_CLEARANCE_M else 'x0.5 caps: ' + ','.join(r['exceeds_x05_caps'])}")
    (REPORT_DIR / a.out).write_text(json.dumps(out, indent=1, default=lambda o: np.asarray(o).tolist()))
    print(f"-> {REPORT_DIR / a.out}")


if __name__ == "__main__":
    main()
