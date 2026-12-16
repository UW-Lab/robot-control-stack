"""Kinematics sanity check (§2 of the matching plan), under config.py.

Moves one arm through ~10 sim-checked joint configurations (each from home and back), and at each
compares the flange pose in the robot base frame from three kinematic models at the SAME measured q:
  ref   libfranka O_T_EE (robot-side model; Desk F_T_EE is identity, so this is the flange F)
  mj    MuJoCo FK of the sim scene (EmptyWorldFR3Duo), link7 + 0.107 m = attachment_site
  pin   RCS's Pinocchio FK (rcs.common.Pin on fr3.xml, attachment_site), which RCS uses for
        Cartesian control and IK on the real robot
Reported per pose: position error [mm] and rotation error [deg]; plus the mean rotation offset,
which would expose a constant frame-convention difference (e.g. a flange rotated about z).

Catches: joint order / sign / zero-offset differences, flange frame convention, link lengths.
Cannot catch (no ground truth here): the RCS TCP offset of the Robotiq (Desk EE is identity) and
the mount transform robot_to_shared_base_frame; those need an external measurement.

Usage:
  python kinematics_check.py --backend sim     # dry run of the motion (ref = sim, so mj errors are 0)
  python kinematics_check.py --backend real    # on the robot
  python kinematics_check.py --check-only
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import rcs
from backends import Checker, RealBackend, Runner, SimBackend, save_log, sim_flange_in_base
from config import ARMS, MIRROR, START_TOL, q_home, run_metadata
from sim_env import SimMatchConfig, get_sim, make_sim_env, reset_arms

SETTLE_S = 1.5
MAX_POSES = 10
# right-arm offsets from home (mirrored for the left arm): every joint moved alone (alternating
# directions), then two combined poses, then the opposite directions as spares. The first MAX_POSES
# that pass the checks are used, so the selection always covers all 7 joints.
OFFSETS = {
    "j1+": [0.4, 0, 0, 0, 0, 0, 0], "j2-": [0, -0.3, 0, 0, 0, 0, 0],
    "j3+": [0, 0, 0.4, 0, 0, 0, 0], "j4+": [0, 0, 0, 0.4, 0, 0, 0],
    "j5-": [0, 0, 0, 0, -0.5, 0, 0], "j6+": [0, 0, 0, 0, 0, 0.4, 0],
    "j7+": [0, 0, 0, 0, 0, 0, 0.6],
    "combo_a": [-0.3, 0.25, 0.3, 0.3, 0.4, -0.3, 0.5],
    "combo_b": [0.2, -0.2, -0.3, -0.2, -0.4, 0.3, -0.5],
    "j6-": [0, 0, 0, 0, 0, -0.4, 0],
    "j1-": [-0.4, 0, 0, 0, 0, 0, 0], "j2+": [0, 0.35, 0, 0, 0, 0, 0],
    "j3-": [0, 0, -0.4, 0, 0, 0, 0], "j4-": [0, 0, 0, -0.3, 0, 0, 0],
    "j5+": [0, 0, 0, 0, 0.5, 0, 0], "j7-": [0, 0, 0, 0, 0, 0, -0.6],
}


def select_poses(arm: str) -> dict[str, np.ndarray]:
    sign = np.ones(7) if arm == "right" else MIRROR
    chk, poses = Checker(arm), {}
    for name, off in OFFSETS.items():
        q = q_home(arm) + sign * np.asarray(off, dtype=float)
        ok, msg = chk.pose_ok(q)
        if ok:
            ok, pmsg = chk.path_ok(q_home(arm), q)
            msg += f"; path: {pmsg}"
        use = ok and len(poses) < MAX_POSES
        print(f"  {'OK  ' if use else ('SKIP' if not ok else 'FULL')} {name:8s} {np.array2string(q, precision=3)}  {msg}")
        if use:
            poses[name] = q
    chk.close()
    return poses


def rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation vector of R, accurate near identity (atan2, not arccos)."""
    w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s, c = np.linalg.norm(w), (np.trace(R) - 1) / 2
    ang = np.arctan2(s, c)
    return w * (ang / s) if s > 1e-15 else w


def rot_err_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(rotvec(Ra.T @ Rb))))


def compare(arm: str, samples: dict[str, dict]) -> dict:
    env = make_sim_env(SimMatchConfig())
    sim = get_sim(env)
    fr3 = rcs.ROBOTS[rcs.common.RobotType.FR3]
    pin = rcs.common.Pin(fr3.mjcf_model_path, fr3.attachment_site)
    other = [a for a in ARMS if a != arm][0]
    out = {}
    for name, s in samples.items():
        q, T_ref = s["q"], s["O_T_F"]
        reset_arms(env, {arm: q, other: q_home(other)})
        T_mj = sim_flange_in_base(sim.model, sim.data, arm)
        T_pin = np.asarray(pin.forward(q).pose_matrix())
        out[name] = {"q": q}
        for k, T in (("mj", T_mj), ("pin", T_pin)):
            out[name][f"{k}_pos_err_mm"] = float(np.linalg.norm(T[:3, 3] - T_ref[:3, 3]) * 1e3)
            out[name][f"{k}_pos_err_vec_mm"] = (T[:3, 3] - T_ref[:3, 3]) * 1e3
            out[name][f"{k}_rot_err_deg"] = rot_err_deg(T_ref[:3, :3], T[:3, :3])
            # rotation offset expressed in the flange frame: R_ref^T R_model
            out[name][f"{k}_rot_offset_rotvec"] = rotvec(T_ref[:3, :3].T @ T[:3, :3])
    env.close()
    summary = {}
    for k in ("mj", "pin"):
        pe = np.array([v[f"{k}_pos_err_mm"] for v in out.values()])
        re = np.array([v[f"{k}_rot_err_deg"] for v in out.values()])
        rv = np.array([v[f"{k}_rot_offset_rotvec"] for v in out.values()])
        summary[k] = {"pos_err_mm_max": float(pe.max()), "pos_err_mm_mean": float(pe.mean()),
                      "rot_err_deg_max": float(re.max()), "rot_err_deg_mean": float(re.mean()),
                      "mean_rot_offset_deg_xyz": np.degrees(rv.mean(0)), "rot_offset_spread_deg": float(np.degrees(rv.std(0)).max())}
    return {"per_pose": out, "summary": summary}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--arm", choices=list(ARMS), default="right")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "logs")
    args = ap.parse_args()

    print(f"[checks] {args.arm} arm, other arm assumed at home")
    poses = select_poses(args.arm)
    if args.check_only:
        return
    if not poses:
        sys.exit("no valid poses")
    if args.backend == "real":
        est = sum(2 * np.abs(p - q_home(args.arm)).max() / 0.15 + SETTLE_S for p in poses.values())
        print(f"\nREAL ROBOT: {args.arm} arm, {len(poses)} poses, ~{est:.0f} s of motion.")
        print("The other arm must be at home, the workspace clear, the stop button in hand.")
        if input("Type 'go' to start: ").strip() != "go":
            sys.exit("aborted")
        backend = RealBackend(args.arm)
    else:
        backend = SimBackend(args.arm)

    runner, err, samples = Runner(backend, args.arm), None, {}
    try:
        runner.begin_at_home(START_TOL)
        for name, p in poses.items():
            print(f"  {name}")
            runner.ramp(q_home(args.arm), p, f"{name}/out")
            runner.hold(p, SETTLE_S, f"{name}/settle")
            s = backend.read()
            samples[name] = {"q": s["q"], "O_T_F": s["O_T_F"], "dq_max": float(np.abs(s["dq"]).max())}
            runner.ramp(p, q_home(args.arm), f"{name}/back")
    except BaseException as e:  # noqa: BLE001 - always stop the controller and save the log
        err = f"{type(e).__name__}: {e}"
        print(f"\n!! stopped: {err}")
    finally:
        try:
            backend.stop()
        except Exception as e:  # noqa: BLE001
            err = f"{err}; stop: {type(e).__name__}: {e}"
            print(f"!! while stopping the controller: {e}")
    if err and args.backend == "real":
        print("If the robot is in a reflex/error state, clear it in Desk (or automatic error recovery) before the next run.")

    result = compare(args.arm, samples) if samples else {}
    tag = f"{time.strftime('%Y%m%d-%H%M%S')}_{args.backend}_{args.arm}"
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {**run_metadata(args.arm, args.backend), "backend_cfg": backend.cfg, "error": err}
    save_log(args.out / f"kin_{tag}", runner.rows, meta, {"poses": poses, "samples": samples, "result": result})

    print(f"\nlog: {args.out / f'kin_{tag}'}.npz / _meta.json")
    if not result:
        return
    np.set_printoptions(precision=3, suppress=True, sign=" ")
    print(f"\n{'pose':8s} {'mj pos mm':>10s} {'mj rot deg':>11s} {'pin pos mm':>11s} {'pin rot deg':>12s}  max|dq| at sample")
    for name, r in result["per_pose"].items():
        print(f"{name:8s} {r['mj_pos_err_mm']:10.2e} {r['mj_rot_err_deg']:11.2e} {r['pin_pos_err_mm']:11.2e} "
              f"{r['pin_rot_err_deg']:12.2e}  {samples[name]['dq_max']:.4f}")
    for k, s in result["summary"].items():
        print(f"\n[{k} vs libfranka] pos err max {s['pos_err_mm_max']:.3f} mm (mean {s['pos_err_mm_mean']:.3f}), "
              f"rot err max {s['rot_err_deg_max']:.4f} deg (mean {s['rot_err_deg_mean']:.4f})")
        print(f"  mean rotation offset (flange frame) {np.asarray(s['mean_rot_offset_deg_xyz'])} deg, "
              f"spread {s['rot_offset_spread_deg']:.4f} deg")


if __name__ == "__main__":
    main()
