"""MuJoCo side of FR3 real-to-sim controller matching (see ../fr3_real2sim_controller_matching.md).

Builds the frozen matching configuration on top of RCS's EmptyWorldFR3Duo:
joint control, async at 20 Hz, no realtime, headless, absolute targets, no cameras,
gravity compensation on, Robotiq + D405 mount attached as payload.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from dataclasses import asdict, dataclass, field

import mujoco as mj
import numpy as np
from rcs._core.sim import SimConfig
from rcs.envs.base import ControlMode, RelativeTo
from rcs.envs.configs import EmptyWorldFR3Duo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # duo_config.py
from duo_config import apply_calibrated_mount  # noqa: E402
from sim_gripper import apply_gripper_force, apply_gripper_servo, apply_gripper_width_map  # noqa: E402

ARMS = ("left", "right")
FREQUENCY = 20


@dataclass
class SimMatchConfig:
    frequency: int = FREQUENCY
    add_gravcomp: bool = True
    # None keeps the MJCF actuator gains (4500/4500/3500/3500/2000/2000/2000, kv = kp/10)
    kp: list[float] | None = None
    kv: list[float] | None = None
    # bodies NOT gravity-compensated, e.g. {"left_d405_mount", ...} if Desk's load does not include them
    gravcomp_ignore: set[str] = field(default_factory=set)
    # --- matching knobs (§7). None keeps the MJCF value; lists are per joint of the matched arm.
    # ramp each new target linearly from the previous one over 1/frequency in 2 ms stairs, like RCS's
    # LinearJointPositionTrajInterpolator on the real robot (instead of jumping the actuator setpoint)
    interp: bool = False
    frictionloss: list[float] | None = None  # [Nm]
    damping: list[float] | None = None  # [Nm s/rad], passive joint damping
    armature: list[float] | None = None  # [kg m^2], reflected rotor inertia
    bias: list[float] | None = None  # [Nm], constant joint torque (gravity-model / sensor offset of the real arm)
    # [rad] (about world x, world y): true gravity = R(grav_tilt) g_model, while the controller (libfranka with
    # Desk's mount angles) compensates g_model. Applied as the pose-dependent residual sum_b m_b J_b^T (g_true -
    # g_model) over the arm's subtree (osc_sysid_plan.md §9.4). None: no tilt.
    grav_tilt: list[float] | None = None
    # arm dofs' frictionloss constraint (solref [timeconst, dampratio], solimp) and the scene's noslip iterations;
    # None keeps the MJCF value. fit-osc-v2.3 turns noslip off (mujoco_warp has none) and stiffens the friction
    # constraint instead (osc_sysid_plan.md §9.6).
    friction_solref: list[float] | None = None
    friction_solimp: list[float] | None = None
    noslip_iterations: int | None = None
    # --- torque-level control (§9c.1): instead of MuJoCo position actuators, run the real joint
    # controller at 1 kHz: tau = kp (q_d - q) - kv dq on the 500 Hz ramp, then
    # franka::limitRate(tau_rate, tau, tau_J_d) with tau_J_d reported tau_lag cycles late, then the
    # torque clamp. Needs kp/kv and interp. Timestep becomes 1 ms.
    torque_ctrl: bool = False
    tau_rate: float = 1000.0  # [Nm/s]
    tau_lag: int = 0  # [1 ms cycles]
    torque_limit: list[float] | None = None  # [Nm], None: no clamp
    torque_timestep: float = 0.001  # [s] physics step in torque mode (RCS's duo scene uses 0.002)
    # --- stick-slip (osc_sysid_plan.md §3): per joint, the frictionloss level switches every physics
    # step between static = static_ratio * kinetic while |dq| < stick_vel and kinetic (frictionloss)
    # while moving. MuJoCo's frictionloss stays a constraint, so sticking is stable. None: one level.
    static_ratio: list[float] | None = None
    stick_vel: list[float] | None = None  # [rad/s]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["gravcomp_ignore"] = sorted(self.gravcomp_ignore)
        return d


def make_sim_env(mcfg: SimMatchConfig | None = None, realistic_gripper: bool = False):
    """realistic_gripper: sim_gripper width map + stiffer servo (the command shaping is the caller's:
    sim_gripper.GripperShaper / GripperShaperWrapper)."""
    mcfg = mcfg or SimMatchConfig()
    creator = EmptyWorldFR3Duo()
    cfg = apply_calibrated_mount(creator.config())  # right arm at its calibrated pose (duo_config.py)
    if realistic_gripper:
        apply_gripper_width_map(cfg)
    cfg.sim_cfg = SimConfig(async_control=True, realtime=False, frequency=mcfg.frequency)
    cfg.control_mode = ControlMode.JOINTS
    cfg.relative_to = RelativeTo.NONE
    cfg.max_relative_movement = None
    cfg.camera_cfgs = None
    cfg.headless = True
    cfg.add_gravcomp = mcfg.add_gravcomp
    cfg.gravcomp_ignore = set(mcfg.gravcomp_ignore)
    cfg.wrapper_cfg.home_on_reset = False
    if (mcfg.kp is None) != (mcfg.kv is None):
        raise ValueError("kp and kv must both be set or unset")
    if mcfg.kp is not None:
        for rcfg in cfg.robot_cfgs.values():
            rcfg.kp = list(mcfg.kp)
            rcfg.kv = list(mcfg.kv)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        env = creator.create_env(cfg)
    env.reset()
    if realistic_gripper:
        apply_gripper_force(apply_gripper_servo(env))
    return env


def apply_joint_params(model: mj.MjModel, arm: str, mcfg: SimMatchConfig) -> None:
    """Write the per-joint dof parameters of mcfg into the model, for one arm."""
    _, dadr, _ = arm_joint_ids(model, arm)
    for name in ("frictionloss", "damping", "armature"):
        v = getattr(mcfg, name)
        if v is not None:
            getattr(model, f"dof_{name}")[dadr] = np.asarray(v, dtype=float)


def get_sim(env):
    return env.get_wrapper_attr("sim")


def arm_joint_ids(model: mj.MjModel, arm: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """qpos addresses, dof addresses and actuator ids of one arm's 7 joints."""
    jids = [model.joint(f"robot{arm}_fr3_joint{i}").id for i in range(1, 8)]
    qadr = np.array([model.jnt_qposadr[j] for j in jids])
    dadr = np.array([model.jnt_dofadr[j] for j in jids])
    aids = np.array([model.actuator(f"robot{arm}_fr3_joint{i}").id for i in range(1, 8)])
    return qadr, dadr, aids


def reset_arms(env, q0: dict[str, np.ndarray]) -> None:
    """Put each given arm at q0 at rest: qpos = ctrl = q0, all velocities, accelerations
    and actuator states zero. Replaces SimRobot.set_joints_hard, which leaves qvel untouched.

    The RCS robot state (target/previous angles) is not touched; the first env.step()
    after this sets new targets anyway.
    """
    sim = get_sim(env)
    m, d = sim.model, sim.data
    for arm, q in q0.items():
        qadr, _, aids = arm_joint_ids(m, arm)
        d.qpos[qadr] = q
        d.ctrl[aids] = q
    d.qvel[:] = 0
    d.qacc[:] = 0
    d.qacc_warmstart[:] = 0
    d.act[:] = 0
    d.qfrc_applied[:] = 0
    d.xfrc_applied[:] = 0
    mj.mj_forward(m, d)


def arm_state(env, arm: str) -> dict[str, np.ndarray]:
    sim = get_sim(env)
    m, d = sim.model, sim.data
    qadr, dadr, aids = arm_joint_ids(m, arm)
    return {
        "t": np.array(d.time),
        "q": d.qpos[qadr].copy(),
        "dq": d.qvel[dadr].copy(),
        "ctrl": d.ctrl[aids].copy(),
        "tau_act": d.actuator_force[aids].copy(),
    }


def flange_payload(model: mj.MjModel, arm: str) -> dict[str, float]:
    """Mass carried beyond link7 of one arm, split by gravity compensation."""
    link7 = model.body(f"robot{arm}_fr3_link7").id
    total = comp = 0.0
    for b in range(model.nbody):
        p = b
        while p not in (0, link7):
            p = model.body_parentid[p]
        if p == link7 and b != link7:
            total += model.body_mass[b]
            comp += model.body_mass[b] * model.body_gravcomp[b]
    return {"total_kg": total, "compensated_kg": comp}
