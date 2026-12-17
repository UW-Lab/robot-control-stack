"""Check rcs.sim.franka_osc (the packaged OSC + fitted plant) against this folder's twin.

Replays logged OSC trajectories through both:
  twin     osc_runner.SimOSCRunnerBackend with fit_tilt / fit_noslip.cfg_from_x(<report x>)  (how the model was scored)
  package  FrankaOSCArm + load_sysid(sysid/fr3_duo_osc_fit-osc-<model>.yaml) on a plain duo scene
and prints the max / RMS difference of q and the TCP between them, plus each one's error to the real log.
They should agree to numerical precision (same math, same scene), so any gap is a porting bug.

    python franka_osc_check.py [--arm right] [--n 4] [--model v2.3]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

import mujoco as mj
import numpy as np

from config import HERE, q_home
from metrics import REPORT_DIR
from rcs.sim.franka_osc import ArmNames, FrankaOSCArm, load_sysid
from sim_env import SimMatchConfig, get_sim, make_sim_env, reset_arms, arm_joint_ids

YAML = HERE.parent / "sysid" / "fr3_duo_osc_fit-osc-{model}.yaml"


def rot_err(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.arccos(np.clip(c, -1, 1)))


def run_package(env, arm, plant, ocfg, rows, s, e):
    sim = get_sim(env)
    m, d = sim.model, sim.data
    other = "left" if arm == "right" else "right"
    reset_arms(env, {arm: rows[s - 1]["q"], other: q_home(other)})
    oa = FrankaOSCArm(m, d, ArmNames.fr3(f"robot{arm}_"), plant, ocfg)
    oa.start()
    _, _, aids_o = arm_joint_ids(m, other)
    out = {}
    for i in range(s, e):
        d.ctrl[aids_o] = q_home(other)
        oa.set_target(rows[i]["T_target"])
        for _ in range(round(1.0 / ocfg.policy_rate / m.opt.timestep)):
            oa.pre_step()
            sim.step(1)
        oa._update()
        out[i] = (oa.tcp_pose(), oa.q)
    return out


_STACK: dict = {}


def run_stack(env, arm, plant, ocfg, rows, s, e):
    """The same through the RCS env stack: OSCSimEnv -> RobotWrapper(CARTESIAN_TQuat) -> SimOSCRobot."""
    import rcs
    from rcs.envs.base import ControlMode, RobotWrapper
    from rcs.envs.sim import OSCSimEnv, RobotSimWrapper
    from rcs.sim.franka_osc import SimOSCRobot, mat2quat

    sim = get_sim(env)
    m, d = sim.model, sim.data
    other = "left" if arm == "right" else "right"
    if arm not in _STACK:  # one robot per sim for its lifetime (its C++ callbacks stay registered)
        rcfg = env.unwrapped.envs[arm].get_wrapper_attr("robot").get_config()
        rcfg.tcp_offset = rcs.common.Pose()
        fr3 = rcs.ROBOTS[rcs.common.RobotType.FR3]
        ik = rcs.common.Pin(rcfg.kinematic_model_path, fr3.attachment_site, urdf=False)
        robot = SimOSCRobot(sim, ik, rcfg, plant, ocfg)
        _STACK[arm] = (robot, RobotSimWrapper(RobotWrapper(OSCSimEnv(sim, [robot]), robot, ControlMode.CARTESIAN_TQuat,
                                                           home_on_reset=False)))
    robot, stack = _STACK[arm]
    robot.osc.set_osc_config(ocfg)
    reset_arms(env, {arm: rows[s - 1]["q"], other: q_home(other)})  # after the robot (its constructor homes)
    robot.start_osc()
    _, _, aids_o = arm_joint_ids(m, other)
    out = {}
    for i in range(s, e):
        d.ctrl[aids_o] = q_home(other)
        T = rows[i]["T_target"]
        qw = mat2quat(T[:3, :3])
        obs, *_ = stack.step({"tquat": np.r_[T[:3, 3], qw[1:], qw[0]]})
        out[i] = (robot.osc.flange_pose(), np.asarray(obs["joints"]))
    return out


def run_twin(arm, x, rows, s, e, ocfg_twin, model):
    import fit_noslip
    import fit_tilt
    from osc_runner import SimOSCRunnerBackend
    cfg_from_x = {"v2.2": fit_tilt.cfg_from_x, "v2.3": fit_noslip.cfg_from_x}[model]
    b = SimOSCRunnerBackend(arm, cfg_from_x(arm, x), ocfg_twin)
    b.reset(rows[s - 1]["q"])
    out = {}
    for i in range(s, e):
        b.command_pose(rows[i]["T_target"])
        st = b.read()
        out[i] = (st["O_T_TCP"], st["q"])
    b.stop()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="right", choices=["right", "left"])
    ap.add_argument("--n", type=int, default=4, help="taper2 trajectories at the task bases (plus n//2 home pass-3 ones)")
    ap.add_argument("--stack", action="store_true", help="package through the RCS env stack (SimOSCRobot)")
    ap.add_argument("--model", default="v2.3", choices=["v2.2", "v2.3"])
    a = ap.parse_args()
    import fit_osc

    rep = json.loads((REPORT_DIR / f"fit_tilt_{a.arm}.json").read_text())
    t = rep["items"]["test"]
    sel = t["task_taper"][: a.n] + t["home_pass3"][: max(1, a.n // 2)]
    plant, ocfg = load_sysid(str(YAML).format(model=a.model), a.arm)
    env = make_sim_env(SimMatchConfig())
    get_sim(env).model.opt.timestep = plant.physics_timestep
    worst = 0.0
    for it in sel:
        rows, s, e, idx, ocfg_twin = fit_osc._segment(it["stem"], it["name"])
        tw = run_twin(a.arm, rep["x"], rows, s, e, ocfg_twin, a.model)
        # the log's own controller settings (home pass-3 logs are osc-20hz-v2: fixed q_ns = duo home)
        oc = replace(ocfg, kp_p=list(ocfg_twin.kp_p), kp_r=ocfg_twin.kp_r, nullspace_kp=ocfg_twin.nullspace_kp,
                     nullspace_kd=ocfg_twin.nullspace_kd, nullspace_q_mode=ocfg_twin.nullspace_q_mode,
                     nullspace_q=list(ocfg_twin.nullspace_q if ocfg_twin.nullspace_q is not None else q_home(a.arm)))
        pk = (run_stack if a.stack else run_package)(env, a.arm, plant, oc, rows, s, e)
        dq = np.array([tw[i][1] - pk[i][1] for i in idx])
        dp = np.array([tw[i][0][:3, 3] - pk[i][0][:3, 3] for i in idx])
        dr = np.array([rot_err(tw[i][0][:3, :3], pk[i][0][:3, :3]) for i in idx])
        real = lambda o: np.sqrt(np.mean([np.sum((rows[i]["O_T_TCP"][:3, 3] - o[i][0][:3, 3]) ** 2) for i in idx])) * 1e3  # noqa: E731
        worst = max(worst, np.abs(dq).max())
        print(f"{it['name'][:40]:40s} twin-vs-package |dq| max {np.abs(dq).max() * 1e3:.4f} mrad, "
              f"|dp| max {np.abs(dp).max() * 1e3:.4f} mm, rot max {dr.max() * 1e3:.4f} mrad | "
              f"real-vs-sim p rms twin {real(tw):.3f} / package {real(pk):.3f} mm", flush=True)
    print(f"worst |dq| {worst * 1e3:.4f} mrad  (mujoco {mj.__version__})")


if __name__ == "__main__":
    main()
