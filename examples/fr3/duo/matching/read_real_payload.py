"""Reads what the real FR3's gravity compensation assumes, and checks it against the sim (§0.2).

Read-only: connects to the arm, does one readOnce, nothing moves. Constructing the RCS
Franka object does set RCS's default collision thresholds and guiding mode, as any RCS env does.

For the tau_J check the arm should be at rest with brakes OPEN (Desk: joints unlocked, robot idle,
nobody touching it). Then tau_J is the link-side torque holding the arm up, i.e. the true gravity
torque including the real payload. It is compared to the sim's gravity torque at the same q,
with the sim payload (Robotiq + D405 mount, ~1.20 kg).

Usage: python read_real_payload.py left|right [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from duo_config import LabFrankaDuoEnv  # noqa: E402
from rcs_fr3._core import hw  # noqa: E402
from sim_env import SimMatchConfig, arm_joint_ids, flange_payload, get_sim, make_sim_env, reset_arms  # noqa: E402

IPS = {"left": LabFrankaDuoEnv.left_ip, "right": LabFrankaDuoEnv.right_ip}
MODES = {0: "Other", 1: "Idle", 2: "Move", 3: "Guiding", 4: "Reflex", 5: "UserStopped", 6: "AutomaticErrorRecovery"}


def read_real(arm: str) -> dict:
    cfg = hw.FR3Config(ip=IPS[arm], ignore_realtime=LabFrankaDuoEnv.ignore_realtime)
    robot = hw.Franka(cfg)
    rs = robot.get_state().robot_state
    mode = rs.robot_mode
    return {
        "arm": arm,
        "ip": IPS[arm],
        "robot_mode": MODES.get(int(mode), str(mode)) if not hasattr(mode, "name") else mode.name,
        "time": rs.time,
        "q": list(rs.q),
        "dq": list(rs.dq),
        "tau_J": list(rs.tau_J),
        "m_ee": rs.m_ee,
        "F_x_Cee": list(rs.F_x_Cee),
        "I_ee": list(rs.I_ee),
        "m_load": rs.m_load,
        "F_x_Cload": list(rs.F_x_Cload),
        "m_total": rs.m_total,
        "F_x_Ctotal": list(rs.F_x_Ctotal),
        "F_T_EE": list(rs.F_T_EE),
        "F_T_NE": list(rs.F_T_NE),
        "NE_T_EE": list(rs.NE_T_EE),
        "O_ddP_O": list(rs.O_ddP_O),
    }


def sim_gravity(arm: str, q: np.ndarray) -> tuple[np.ndarray, dict, np.ndarray]:
    """Sim gravity torque on one arm's joints at q (incl. payload), and gravity in that arm's base frame."""
    env = make_sim_env(SimMatchConfig(add_gravcomp=False))
    sim = get_sim(env)
    m, d = sim.model, sim.data
    reset_arms(env, {arm: q})
    _, dadr, _ = arm_joint_ids(m, arm)
    tau_g = d.qfrc_bias[dadr].copy()  # qvel = 0, so bias = gravity
    base = m.body(f"robot{arm}_fr3_link0").id
    R = d.xmat[base].reshape(3, 3)
    g_base = R.T @ m.opt.gravity
    payload = flange_payload(m, arm)
    env.close()
    return tau_g, payload, g_base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=list(IPS))
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    real = read_real(args.arm)
    q = np.array(real["q"])
    tau_g_sim, payload, g_base_sim = sim_gravity(args.arm, q)
    real["sim_tau_gravity"] = tau_g_sim.tolist()
    real["sim_payload"] = payload
    real["sim_gravity_in_base"] = g_base_sim.tolist()

    np.set_printoptions(precision=3, suppress=True)
    print(f"arm {args.arm} ({real['ip']}), mode {real['robot_mode']}, |dq|max {np.abs(real['dq']).max():.4f}")
    print("\n-- what libfranka compensates (Desk end effector + setLoad) --")
    print(f"m_ee    {real['m_ee']:.3f} kg   F_x_Cee   {np.array(real['F_x_Cee'])}")
    print(f"m_load  {real['m_load']:.3f} kg   F_x_Cload {np.array(real['F_x_Cload'])}")
    print(f"m_total {real['m_total']:.3f} kg   F_x_Ctotal {np.array(real['F_x_Ctotal'])}")
    print(f"sim flange payload {payload['total_kg']:.3f} kg")
    print("\n-- gravity direction in robot base frame --")
    print(f"real O_ddP_O (Desk mounting) {np.array(real['O_ddP_O'])}")
    print(f"sim                          {g_base_sim}")
    print("\n-- gravity torque at current q (meaningful only at rest with brakes open) --")
    print(f"real tau_J     {np.array(real['tau_J'])}")
    print(f"sim  tau_g     {tau_g_sim}")
    # sign convention: tau_J is the torque the joint applies to hold the arm, qfrc_bias is the
    # gravity load, so at rest tau_J ~ +qfrc_bias
    print(f"diff tau_J-sim {np.array(real['tau_J']) - tau_g_sim}")

    if args.json:
        args.json.write_text(json.dumps(real, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
