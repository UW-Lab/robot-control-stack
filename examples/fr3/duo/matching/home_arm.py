"""Move one arm of the duo rig to its DUO home pose (rcs.HOME_POSITIONS["FR3_DUO_<ARM>"]).

Not `python -m rcs_fr3 home`: that uses the single-arm FR3 home pose, which is wrong for this rig.

Reads the current q, checks the straight joint-space path to home in sim (clearance to the mount
and the other arm, with the other arm assumed at ITS home), then moves with RCS's synchronous
libfranka motion generator (smooth joint motion, blocking) at a low speed factor.

Usage: python home_arm.py right|left [--speed 0.1] [--check-only] [--yes]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from duo_config import LabFrankaDuoEnv  # noqa: E402
from rcs_fr3._core import hw  # noqa: E402
from backends import Checker  # noqa: E402
from config import MIN_CLEARANCE_M, q_home  # noqa: E402

AT_HOME_TOL = 0.005  # rad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["left", "right"])
    ap.add_argument("--speed", type=float, default=0.1, help="libfranka speed factor (0-1)")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = ap.parse_args()
    assert 0 < args.speed <= 0.2, "keep the speed factor at or below 0.2"

    rcfg = LabFrankaDuoEnv().config().robot_cfgs[args.arm]
    rcfg.async_control = False
    rcfg.speed_factor = args.speed
    target = q_home(args.arm)
    assert np.allclose(np.asarray(rcfg.q_home), target), "config q_home differs from the duo home pose"

    robot = hw.Franka(rcfg)
    q = np.array(robot.get_state().robot_state.q)
    np.set_printoptions(precision=3, suppress=True)
    print(f"{args.arm} ({rcfg.ip}) current q {q}")
    print(f"{'':{len(args.arm) + len(rcfg.ip) + 4}} home q    {target}")
    print(f"max |q - home| = {np.abs(q - target).max():.4f} rad (joint {np.abs(q - target).argmax() + 1})")
    if np.abs(q - target).max() < AT_HOME_TOL:
        print("already at home, nothing to do")
        return

    chk = Checker(args.arm)
    ok_now, msg_now = chk.clearance(q)[0] >= MIN_CLEARANCE_M, f"clearance at current q {chk.clearance(q)[0] * 100:.1f} cm"
    ok, msg = chk.path_ok(q, target)
    chk.close()
    print(f"{msg_now}; path to home: {msg}")
    if not (ok and ok_now):
        sys.exit("path check failed: move the arm closer to home by hand (guiding mode) and retry")
    if args.check_only:
        return
    if not args.yes and input(f"Move {args.arm} arm to home at speed factor {args.speed}? Type 'go': ").strip() != "go":
        sys.exit("aborted")
    robot.move_home()
    q = np.array(robot.get_state().robot_state.q)
    print(f"done, max |q - home| = {np.abs(q - target).max():.4f} rad")


if __name__ == "__main__":
    main()
