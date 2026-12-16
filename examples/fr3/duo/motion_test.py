"""First motion test for the duo FR3 rig: reset to home, then +5 mm / -5 mm in z, one arm at a time."""

import sys
import time

import numpy as np
from duo_config import LabFrankaDuoEnv

STEP_M = 0.005
ARMS = ("left", "right")


def ee(obs, arm):
    return np.asarray(obs[arm]["xyzrpy"][:3])


def main():
    creator = LabFrankaDuoEnv()
    cfg = creator.config()
    cfg.max_relative_movement = (0.01, np.deg2rad(5))  # hard cap per step
    for robot_cfg in cfg.robot_cfgs.values():
        robot_cfg.speed_factor = 0.1
        robot_cfg.async_control = False  # step() blocks until the target is reached
    env = creator.create_env(cfg)
    try:
        obs, _ = env.reset()  # homes both arms (they already rest within ~1 deg of home)
        print("obs keys per arm:", {a: sorted(obs[a].keys()) for a in ARMS})
        start = {a: ee(obs, a) for a in ARMS}
        print("after reset, EE xyz (shared frame):", {a: np.round(start[a], 4).tolist() for a in ARMS})

        zero = np.zeros(6)
        for arm in ARMS:
            for dz in (STEP_M, -STEP_M):
                act = {a: {"xyzrpy": zero.copy(), "gripper": np.array([1.0])} for a in ARMS}
                act[arm]["xyzrpy"][2] = dz
                before = {a: ee(obs, a) for a in ARMS}
                obs, *_ = env.step(act)
                time.sleep(0.5)
                after = {a: ee(obs, a) for a in ARMS}
                delta = {a: np.round((after[a] - before[a]) * 1000, 2).tolist() for a in ARMS}
                print(f"{arm} dz={dz * 1000:+.0f} mm -> measured delta (mm): {delta}")

        final = {a: ee(obs, a) for a in ARMS}
        print("net drift from start (mm):", {a: np.round((final[a] - start[a]) * 1000, 2).tolist() for a in ARMS})
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
