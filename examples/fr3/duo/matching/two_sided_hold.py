"""Two-sided static hold on one FR3 arm (§0.2 / §2 of the matching plan), under config.py.

At each test pose p, for side s in (+1, -1):
  1. ramp all joints to p + s*DELTA, settle,
  2. ramp to p over RAMP_IN_S, so every joint arrives from the same side,
  3. hold p for HOLD_S and record.
At rest the RCS joint controller's torque (tau_J_d ~ Kp*(p - q)) equals what the robot's internal
gravity model gets wrong, plus static friction, whose sign follows the approach side. So per joint:
  gravity-model error  ~ mean over sides of tau_J_d
  static friction      ~ half the difference between sides (a lower bound: a joint can stick
                         anywhere inside its friction band)

Safety (backends.py / config.py): sim-checked poses and paths (clearance to the mount and the other
arm at home), limit margins, ramped transfers, start-at-home check, tracking/speed watchdog, the
controller is stopped and the log saved on any exit. The OTHER arm must be at its home pose.

Usage:
  python two_sided_hold.py --backend sim  [--arm right] [--real-gains]   # dry run / sim reference
  python two_sided_hold.py --backend real [--arm right]                   # on the robot
  python two_sided_hold.py --check-only                                    # only print poses + checks
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from backends import Checker, RealBackend, Runner, SimBackend, save_log
from config import ARMS, FREQ, MIRROR, REAL, START_TOL, q_home, run_metadata
from sim_env import SimMatchConfig

DELTA = 0.05  # rad, approach offset
SETTLE_S = 1.5  # at p + s*DELTA
RAMP_IN_S = 1.0  # p + s*DELTA -> p
HOLD_S = 5.0  # recorded hold
STAT_LAST_S = 2.0  # statistics over the last part of the hold

# offsets from home, for the right arm; mirrored for the left arm. Candidates failing the checks are dropped.
CANDIDATE_OFFSETS = {
    "home": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "lean_fwd": [0.0, 0.3, 0.0, 0.3, 0.0, 0.0, 0.0],
    "lean_back": [0.0, -0.25, 0.0, -0.2, 0.0, 0.2, 0.0],
    "j1_out": [-0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "wrist": [0.0, 0.0, 0.0, 0.0, 0.4, -0.3, 0.5],
}


def select_poses(arm: str) -> dict[str, np.ndarray]:
    sign = np.ones(7) if arm == "right" else MIRROR
    chk, poses = Checker(arm), {}
    for name, off in CANDIDATE_OFFSETS.items():
        q = q_home(arm) + sign * np.asarray(off)
        ok, msg = chk.pose_ok(q, DELTA)
        if ok:
            ok, pmsg = chk.path_ok(q_home(arm), q)
            msg += f"; path from home: {pmsg}"
        print(f"  {'OK  ' if ok else 'SKIP'} {name:10s} {np.array2string(q, precision=3)}  {msg}")
        if ok:
            poses[name] = q
    chk.close()
    return poses


def run(r: Runner, poses: dict[str, np.ndarray]):
    r.begin_at_home(START_TOL)
    q_prev = q_home(r.arm)
    for name, p in poses.items():
        for side, sgn in (("above", 1.0), ("below", -1.0)):
            q_app = p + sgn * DELTA
            print(f"  {name}: approach from {side}")
            r.ramp(q_prev, q_app, f"{name}/{side}/transfer")
            r.hold(q_app, SETTLE_S, f"{name}/{side}/settle")
            r.ramp(q_app, p, f"{name}/{side}/ramp_in", RAMP_IN_S)
            r.hold(p, HOLD_S, f"{name}/{side}/hold")
            q_prev = p
        r.ramp(q_prev, q_home(r.arm), f"{name}/to_home")
        q_prev = q_home(r.arm)


def analyze(rows: list[dict], poses: dict[str, np.ndarray], kp: np.ndarray) -> dict:
    out = {}
    n_last = int(STAT_LAST_S * FREQ)
    for name, p in poses.items():
        res = {}
        for side in ("above", "below"):
            hold = [r for r in rows if r["phase"] == f"{name}/{side}/hold"][-n_last:]
            if hold:
                res[side] = {"q_err": np.mean([r["q"] - p for r in hold], axis=0),
                             "tau_J_d": np.mean([r["tau_J_d"] for r in hold], axis=0),
                             "q_std": np.std([r["q"] for r in hold], axis=0)}
        if len(res) == 2:
            bias_q = (res["above"]["q_err"] + res["below"]["q_err"]) / 2
            out[name] = {**{f"{k}_{s}": v for s in res for k, v in res[s].items()},
                         "gravity_err_tau": (res["above"]["tau_J_d"] + res["below"]["tau_J_d"]) / 2,
                         "friction_tau": (res["below"]["tau_J_d"] - res["above"]["tau_J_d"]) / 2,
                         "gravity_err_q": bias_q, "gravity_err_tau_from_q": -kp * bias_q}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--arm", choices=list(ARMS), default="right")
    ap.add_argument("--real-gains", action="store_true", help="sim only: use the real Kp/Kd instead of the MJCF gains")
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
        print(f"\nREAL ROBOT: {args.arm} arm, poses {list(poses)}, ~{len(poses) * 2 * 12:.0f} s of motion.")
        print("The other arm must be at home, the workspace clear, the stop button in hand.")
        if input("Type 'go' to start: ").strip() != "go":
            sys.exit("aborted")
        backend = RealBackend(args.arm)
    else:
        mcfg = SimMatchConfig(kp=REAL["kp"], kv=REAL["kd"]) if args.real_gains else SimMatchConfig()
        backend = SimBackend(args.arm, mcfg)

    runner, err = Runner(backend, args.arm), None
    try:
        run(runner, poses)
    except BaseException as e:  # noqa: BLE001 - always stop the controller and save the log
        err = f"{type(e).__name__}: {e}"
        print(f"\n!! stopped: {err}")
    finally:
        try:
            backend.stop()
        except Exception as e:  # noqa: BLE001
            err = f"{err}; stop: {type(e).__name__}: {e}"
            print(f"!! while stopping the controller: {e}")
    rows = runner.rows
    if err and args.backend == "real":
        print("If the robot is in a reflex/error state, clear it in Desk (or automatic error recovery) before the next run.")

    result = analyze(rows, poses, np.asarray(REAL["kp"]))
    tag = f"{time.strftime('%Y%m%d-%H%M%S')}_{args.backend}{'_realgains' if args.real_gains else ''}_{args.arm}"
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {**run_metadata(args.arm, args.backend), "backend_cfg": backend.cfg, "error": err}
    protocol = {"delta": DELTA, "settle_s": SETTLE_S, "ramp_in_s": RAMP_IN_S, "hold_s": HOLD_S, "stat_last_s": STAT_LAST_S}
    save_log(args.out / f"hold_{tag}", rows, meta, {"protocol": protocol, "poses": poses, "result": result})

    np.set_printoptions(precision=2, suppress=True, sign=" ")
    print(f"\nlog: {args.out / f'hold_{tag}'}.npz / _meta.json")
    if rows:
        tw = np.diff([r["t_wall"] for r in rows])
        sr = np.array([r["success_rate"] for r in rows])
        print(f"step period: mean {tw.mean() * 1e3:.1f} ms, std {tw.std() * 1e3:.2f} ms, max {tw.max() * 1e3:.1f} ms;"
              f" control success rate min {sr.min():.3f} mean {sr.mean():.4f}")
    for name, r in result.items():
        print(f"\n[{name}]")
        print(f"  q err above  [mrad] {r['q_err_above'] * 1e3}")
        print(f"  q err below  [mrad] {r['q_err_below'] * 1e3}")
        print(f"  gravity-model error, tau_J_d [Nm] {r['gravity_err_tau']}")
        print(f"  gravity-model error, -Kp*q   [Nm] {r['gravity_err_tau_from_q']}")
        print(f"  static friction              [Nm] {r['friction_tau']}")


if __name__ == "__main__":
    main()
