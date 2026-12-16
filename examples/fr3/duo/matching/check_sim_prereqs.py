"""Checks the sim-side prerequisites (§0 of the matching plan):

1. reset_arms puts an arm at an arbitrary q0 at rest,
2. gravity compensation holds the arm with the real FR3 gains (Kp 100.., Kd 20..),
3. without it, the arm sags (to show what it would cost),
4. one env step advances exactly 1/frequency of sim time.

Usage: python check_sim_prereqs.py
"""

from __future__ import annotations

import numpy as np
import rcs
from sim_env import ARMS, SimMatchConfig, arm_state, flange_payload, get_sim, make_sim_env, reset_arms

REAL_KP = [100.0, 100.0, 100.0, 100.0, 75.0, 150.0, 50.0]
REAL_KD = [20.0, 20.0, 20.0, 20.0, 7.5, 15.0, 5.0]
HOLD_S = 10.0


def q_home(arm: str) -> np.ndarray:
    return np.asarray(rcs.HOME_POSITIONS[f"FR3_DUO_{arm.upper()}"], dtype=float)


def hold(env, q0: dict[str, np.ndarray], seconds: float, freq: int) -> dict[str, np.ndarray]:
    reset_arms(env, q0)
    if (n := get_sim(env).data.ncon) > 0:
        raise RuntimeError(f"start pose is in contact ({n} contacts), pick another pose")
    action = {arm: {"joints": q0[arm], "gripper": np.array([1.0], dtype=np.float32)} for arm in ARMS}
    for _ in range(int(seconds * freq) + 1):  # +1: the last action is simulated on the next step
        env.step(action)
    return {arm: arm_state(env, arm)["q"] - q0[arm] for arm in ARMS}


def main():
    q0 = {arm: q_home(arm) for arm in ARMS}
    # second pose: each arm in turn leans forward (joint 2 +0.4, joint 4 +0.4), where the
    # gravity load is larger; the other arm stays home so the grippers do not touch
    lean = np.array([0.0, 0.4, 0.0, 0.4, 0.0, 0.0, 0.0])
    q_lean = {arm: {a: q0[a] + (lean if a == arm else 0) for a in ARMS} for arm in ARMS}

    cases = [
        ("MJCF gains, gravcomp", SimMatchConfig()),
        ("real gains, gravcomp", SimMatchConfig(kp=REAL_KP, kv=REAL_KD)),
        ("real gains, NO gravcomp", SimMatchConfig(kp=REAL_KP, kv=REAL_KD, add_gravcomp=False)),
    ]
    for name, mcfg in cases:
        env = make_sim_env(mcfg)
        sim = get_sim(env)
        if name == cases[0][0]:
            for arm in ARMS:
                print(f"[payload] {arm}: {flange_payload(sim.model, arm)}")
            # reset check
            reset_arms(env, q_lean["left"])
            st = arm_state(env, "left")
            assert np.allclose(st["q"], q_lean["left"]["left"]) and np.allclose(st["dq"], 0), st
            t0 = sim.data.time
            env.step({arm: {"joints": q_lean["left"][arm], "gripper": np.array([1.0], dtype=np.float32)} for arm in ARMS})
            print(f"[step] sim time per env step: {sim.data.time - t0:.4f} s (expected {1 / mcfg.frequency:.4f})")
            print("[reset] OK: qpos = q0, qvel = 0")
        for pose_name, q, arms in (("home", q0, ARMS), ("lean", q_lean["left"], ["left"]), ("lean", q_lean["right"], ["right"])):
            err = hold(env, q, HOLD_S, mcfg.frequency)
            for arm in arms:
                e = err[arm]
                print(
                    f"[hold {HOLD_S:.0f}s] {name:26s} {pose_name:5s} {arm:5s} "
                    f"max|q-q0| = {np.abs(e).max():.2e} rad  per joint: {np.array2string(e, precision=4)}"
                )
        env.close()


if __name__ == "__main__":
    main()
