"""Clear a reflex / error on one arm (no motion): connect, automatic_error_recovery, report the mode.

    python recover_arm.py left|right

If connecting itself is refused in the error state, clear it by pressing and releasing the user stop
(or in Desk), then run home_arm.py.
"""

from __future__ import annotations

import sys

from backends import RealBackend


def main():
    arm = sys.argv[1] if len(sys.argv) > 1 else "right"
    try:
        b = RealBackend(arm)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"could not connect to the {arm} arm ({type(e).__name__}: {e}).\n"
                 "Press and release the user stop (or clear the error in Desk), then run home_arm.py.")
    print(f"{arm}: mode before recovery: {b.robot.get_state().robot_state.robot_mode}")
    b.robot.automatic_error_recovery()
    print(f"{arm}: mode after recovery:  {b.robot.get_state().robot_state.robot_mode}")


if __name__ == "__main__":
    main()
