"""RCS's real FR3 OSC (rcs_fr3 ``Franka::osc``, async mode) and the fitted joint plant, on any MuJoCo model.

This is the controller + plant model identified on the FR3 duo (``examples/fr3/duo/osc_sysid_plan.md``) and
exported as ``examples/fr3/duo/sysid/fr3_duo_osc_fit-osc-v*.yaml``. It is the same math as the matching twin
(``examples/fr3/duo/matching/osc.py`` + ``backends.py``), packaged so that other MuJoCo scenes (the e2erl rcs
backend) run the identical model; ``examples/fr3/duo/matching/franka_osc_check.py`` checks the two agree.

Per arm, every 1 ms physics step:

  pose target  LinearPoseTrajInterpolator: linear / slerp ramp from the previous goal to the new one over
               1 / policy_rate, updated every 2 ms (500 Hz)
  OSC          tau = Jp^T Lp (Kp e_p - Kd Jp dq) + Jo^T Lo (Kr e_o - Kdr Jo dq)
                     + N (kp_ns (q_ns - q) - kd_ns dq) + N joint-limit avoidance + Coriolis
               M = rigid-body mass matrix without rotor armature (libfranka's model) + residual mass;
               torque cut within 0.1 rad of the controller's joint limits
  torque path  franka::limitRate (tau_rate) against the last reported tau_J_d, then the 87 / 12 Nm clamp
  plant        dof armature / damping, Coulomb friction switching between a static and a kinetic level at
               stick_vel, a constant bias torque, and a gravity-direction tilt residual (all from the fit).
               Gravity itself is compensated by the scene (body gravcomp), like libfranka.

The arm's actuators must be the 7 joint actuators of the arm; ``FrankaOSCArm`` turns them into pure torque
motors. The model timestep must equal the plant's physics_timestep (1 ms).

    plant, ocfg = load_sysid(".../fr3_duo_osc_fit-osc-v2.2.yaml", "right")
    arm = FrankaOSCArm(model, data, ArmNames.fr3("robotright_"), plant, ocfg)
    arm.start()                      # at each episode start (q_ns = current posture in osc_start mode)
    arm.set_target(T_base_tcp)       # every 1 / policy_rate s, 4x4 TCP pose in the arm base (libfranka O)
    for _ in range(50):              # 50 x 1 ms
        arm.pre_step(); sim.step(1)
"""

from __future__ import annotations

import collections
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco as mj
import numpy as np

FLANGE_Z = 0.107  # m, link7 -> flange (libfranka frame F)
# Franka::osc joint-limit table (controller limits, not the URDF ones)
CTRL_Q_MAX = np.array([2.8978, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
CTRL_Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
AVOID_W = np.array([1.0, 1, 1, 1, 1, 10, 10])
# mj_fullM(m, d, dst) since mujoco 3.12; (m, dst, M) before
_FULLM_NEW = "MjData" in mj.mj_fullM.__doc__.split("->")[0]


@dataclass
class FrankaPlant:
    """Fitted joint plant and torque path of one arm (SI units)."""

    friction_kinetic: list[float]
    friction_static: list[float]
    stick_vel: list[float]
    damping: list[float]
    armature: list[float]
    bias: list[float] = field(default_factory=lambda: [0.0] * 7)
    grav_tilt: list[float] = field(default_factory=list)  # [rad] about world x, world y; [] = none
    tau_rate: float = 300.0  # Nm/s
    tau_lag: int = 0  # 1 ms cycles
    torque_limit: list[float] = field(default_factory=lambda: [87.0] * 4 + [12.0] * 3)
    physics_timestep: float = 0.001
    # arm dofs' frictionloss constraint and the scene's noslip pass (fit-osc-v2.3); None keeps the model's
    friction_solref: list[float] | None = None
    friction_solimp: list[float] | None = None
    noslip_iterations: int | None = None
    joint_kp: list[float] | None = None  # the real joint controller (homing between OSC segments)
    joint_kd: list[float] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FrankaOSCConfig:
    """FrankaConfig OSC settings (osc-20hz-v3 by default) and the controller's internal constants."""

    kp_p: list[float] = field(default_factory=lambda: [150.0, 150.0, 150.0])
    kp_r: float = 250.0
    policy_rate: int = 20
    traj_rate: int = 500
    residual_mass: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.1, 0.5, 0.5])
    nullspace_q_mode: str = "osc_start"  # "osc_start": the posture at each start(); "fixed": nullspace_q
    nullspace_q: list[float] | None = None
    nullspace_kp: float = 10.0
    nullspace_kd: float = float(2.0 * np.sqrt(10.0))
    pos_deadband: float = 1e-4  # m
    ori_deadband: float = 5e-3  # on the quaternion vector part
    joint_avoidance: bool = True
    coriolis: bool = True
    tcp_offset: list[list[float]] = field(default_factory=lambda: np.eye(4).tolist())  # flange -> TCP
    config_version: str = "osc-20hz-v3"

    def to_dict(self) -> dict:
        return asdict(self)


def load_sysid(path: str | Path, arm: str) -> tuple[FrankaPlant, FrankaOSCConfig]:
    """Plant and OSC config of one arm from an exported fit YAML (export_sysid.py)."""
    import yaml

    d = yaml.safe_load(Path(path).read_text())["arms"][arm]
    jp, tp, jc, o = d["joint_plant"], d["torque_path"], d["joint_controller"], d["osc"]
    plant = FrankaPlant(
        friction_kinetic=jp["friction_kinetic_nm"],
        friction_static=jp["friction_static_nm"],
        stick_vel=jp["stick_vel_rad_s"],
        damping=jp["damping_nms_rad"],
        armature=jp["armature_kgm2"],
        bias=jp["bias_nm"],
        grav_tilt=list(jp.get("grav_tilt_rad") or []),
        friction_solref=jp.get("friction_solref"),
        friction_solimp=jp.get("friction_solimp"),
        noslip_iterations=jp.get("noslip_iterations"),
        tau_rate=float(tp["tau_rate_nm_s"]),
        tau_lag=int(tp["tau_lag_cycles"]),
        torque_limit=tp["torque_limit_nm"],
        physics_timestep=float(tp["physics_timestep_s"]),
        joint_kp=jc["kp"],
        joint_kd=jc["kd"],
    )
    keys = FrankaOSCConfig.__dataclass_fields__
    ocfg = FrankaOSCConfig(**{k: v for k, v in o.items() if k in keys})
    return plant, ocfg


# ---------------------------------------------------------------- quaternions (w, x, y, z)
def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qconj(a):
    return np.array([a[0], -a[1], -a[2], -a[3]])


def slerp(a, b, t):
    """Eigen::Quaterniond::slerp (shortest path, linear fallback near identical)."""
    d = float(np.dot(a, b))
    ad = abs(d)
    if ad >= 1.0 - 1e-12:
        s0, s1 = 1.0 - t, t
    else:
        th = np.arccos(ad)
        s0, s1 = np.sin((1.0 - t) * th) / np.sin(th), np.sin(t * th) / np.sin(th)
    if d < 0:
        s1 = -s1
    return s0 * a + s1 * b


def mat2quat(R):
    q = np.zeros(4)
    mj.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=float).reshape(9))
    return q


def quat2mat(q):
    R = np.zeros(9)
    mj.mju_quat2Mat(R, np.asarray(q, dtype=float))
    return R.reshape(3, 3)


def pinv_eps(A, eps=0.00025):
    """rcs_fr3 PInverse: SVD, singular values below eps dropped."""
    U, s, Vt = np.linalg.svd(A)
    s_inv = np.where(s < eps, 0.0, 1.0 / np.where(s < eps, 1.0, s))
    return Vt.T @ np.diag(s_inv) @ U.T


class PoseInterp:
    """rcs::common::LinearPoseTrajInterpolator with integer-millisecond controller time."""

    def __init__(self, policy_rate: int, traj_rate: int):
        self.max_ms = 1000.0 / policy_rate
        self.dt_ms = int(round(1000 / traj_rate))
        self.first = True

    def reset(self, t_ms, p_now, q_now, p_goal, q_goal):
        self.last_ms = t_ms
        self.started = False
        if self.first:
            self.p_start, self.q_start = p_now.copy(), q_now.copy()
            self.first = False
        else:
            self.p_start, self.q_start = self.p_goal.copy(), self.q_goal.copy()
        self.p_goal, self.q_goal = np.array(p_goal, float), np.array(q_goal, float)
        if np.dot(self.q_goal, self.q_start) < 0:
            self.q_start = -self.q_start

    def next_step(self, t_ms):
        if not self.started:
            self.start_ms = t_ms
            self.p_t, self.q_t = self.p_start.copy(), self.q_start.copy()
            self.started = True
        if self.last_ms + self.dt_ms <= t_ms:
            s = min(max((t_ms - self.start_ms) / self.max_ms, 0.0), 1.0)
            self.p_t = self.p_start + s * (self.p_goal - self.p_start)
            self.q_t = slerp(self.q_start, self.q_goal, s)
            self.last_ms = t_ms
        return self.p_t, self.q_t


@dataclass
class ArmNames:
    """MJCF names of one FR3 arm."""

    joints: list[str]
    actuators: list[str]
    link0: str
    link1: str
    link7: str

    @classmethod
    def fr3(cls, prefix: str, actuators: list[str] | None = None) -> "ArmNames":
        """RCS FR3 naming, e.g. prefix "robotright_" (actuators default to the joint names)."""
        joints = [f"{prefix}fr3_joint{i}" for i in range(1, 8)]
        return cls(joints, list(actuators or joints), f"{prefix}fr3_link0", f"{prefix}fr3_link1", f"{prefix}fr3_link7")


class FrankaOSCArm:
    """One arm: the real OSC at 1 kHz and the fitted plant, on a model shared with other arms and objects.

    Owns the arm's 7 actuators (turned into torque motors), its dof armature / damping / frictionloss and
    its entries of data.qfrc_applied (bias + gravity tilt + ``extra_qfrc``). Call ``pre_step()`` before
    every physics step; stepping is the caller's (``rcs.sim.Sim.step(1)`` or ``mj_step``).
    """

    def __init__(self, model: mj.MjModel, data: mj.MjData, names: ArmNames, plant: FrankaPlant,
                 ocfg: FrankaOSCConfig | None = None):
        self.m, self.d = model, data
        self.names = names
        self.ocfg = ocfg or FrankaOSCConfig()
        jids = [model.joint(n).id for n in names.joints]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jids])
        self.aids = np.array([model.actuator(n).id for n in names.actuators])
        self.b0, self.b1, self.b7 = (model.body(n).id for n in (names.link0, names.link1, names.link7))
        self.T7F = np.eye(4)
        self.T7F[2, 3] = FLANGE_Z
        self.Mfull = np.zeros((model.nv, model.nv))
        self.jacp, self.jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self.jac_com = np.zeros((3, model.nv))
        self.rne = np.zeros(model.nv)
        self.extra_qfrc = np.zeros(7)  # added to the arm's qfrc_applied (e.g. a DR actuation offset)
        self.mode = "osc"
        self.set_plant(plant)
        self.set_osc_config(self.ocfg)

    # ------------------------------------------------------------ configuration
    def set_plant(self, plant: FrankaPlant):
        """Write the plant into the model (can be called again for domain randomization)."""
        m = self.m
        if abs(m.opt.timestep - plant.physics_timestep) > 1e-9:
            raise ValueError(f"model timestep {m.opt.timestep} != plant physics_timestep {plant.physics_timestep}")
        self.plant = plant
        m.dof_armature[self.dadr] = plant.armature
        m.dof_damping[self.dadr] = plant.damping
        self.f_kin = np.asarray(plant.friction_kinetic, float)
        self.f_stat = np.asarray(plant.friction_static, float)
        self.stick_vel = np.broadcast_to(np.asarray(plant.stick_vel, float), (7,))
        m.dof_frictionloss[self.dadr] = self.f_kin
        if plant.friction_solref is not None:
            m.dof_solref[self.dadr] = plant.friction_solref
        if plant.friction_solimp is not None:
            m.dof_solimp[self.dadr] = plant.friction_solimp
        if plant.noslip_iterations is not None:
            m.opt.noslip_iterations = plant.noslip_iterations  # scene-wide
        # pure torque motors: ctrl = tau
        m.actuator_gainprm[self.aids, :] = 0.0
        m.actuator_gainprm[self.aids, 0] = 1.0
        m.actuator_biasprm[self.aids, :] = 0.0
        m.actuator_ctrllimited[self.aids] = 0
        m.actuator_forcelimited[self.aids] = 0
        self.tau_lim = np.asarray(plant.torque_limit, float)
        self.rate = plant.tau_rate * m.opt.timestep
        self.bias = np.asarray(plant.bias, float)
        self.dg = None
        if plant.grav_tilt and np.any(plant.grav_tilt):
            tx, ty = map(float, plant.grav_tilt)
            cx, sx, cy, sy = np.cos(tx), np.sin(tx), np.cos(ty), np.sin(ty)
            R = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
            g0 = m.opt.gravity.copy()
            self.dg = R @ g0 - g0
            self.msub = float(m.body_subtreemass[self.b1])  # everything moved by joint 1

    def set_osc_config(self, ocfg: FrankaOSCConfig):
        self.ocfg = oc = ocfg
        self.TFT = np.asarray(oc.tcp_offset, dtype=float)
        self.Kp = np.diag(oc.kp_p)
        self.Kd = np.diag(2.0 * np.sqrt(oc.kp_p))
        self.Kr = np.eye(3) * oc.kp_r
        self.Kdr = np.eye(3) * 2.0 * np.sqrt(oc.kp_r)
        self.residual = np.diag(oc.residual_mass)

    # ------------------------------------------------------------ state
    @property
    def q(self) -> np.ndarray:
        return self.d.qpos[self.qadr].copy()

    @property
    def dq(self) -> np.ndarray:
        return self.d.qvel[self.dadr].copy()

    def _update(self):
        m, d = self.m, self.d
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_crb(m, d)
        mj.mj_comVel(m, d)

    def _T(self, b):
        d = self.d
        return np.block([[d.xmat[b].reshape(3, 3), d.xpos[b][:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])

    def tcp_pose(self) -> np.ndarray:
        """4x4 TCP (= flange * tcp_offset) in the arm base (link0 = libfranka O), from the current kinematics."""
        self.T0 = self._T(self.b0)
        self.TW_tcp = self._T(self.b7) @ self.T7F @ self.TFT
        return np.linalg.inv(self.T0) @ self.TW_tcp

    def flange_pose(self) -> np.ndarray:
        return np.linalg.inv(self._T(self.b0)) @ self._T(self.b7) @ self.T7F

    def jacobian(self) -> np.ndarray:
        m, d = self.m, self.d
        mj.mj_jac(m, d, self.jacp, self.jacr, self.TW_tcp[:3, 3], self.b7)
        R0t = self.T0[:3, :3].T
        return np.vstack([R0t @ self.jacp[:, self.dadr], R0t @ self.jacr[:, self.dadr]])

    def mass_matrix(self) -> np.ndarray:
        if _FULLM_NEW:
            mj.mj_fullM(self.m, self.d, self.Mfull)
        else:
            mj.mj_fullM(self.m, self.Mfull, self.d.qM)
        M =self.Mfull[np.ix_(self.dadr, self.dadr)].copy()
        return M - np.diag(self.m.dof_armature[self.dadr]) + self.residual

    def coriolis(self) -> np.ndarray:
        m, d = self.m, self.d
        g = m.opt.gravity.copy()
        m.opt.gravity[:] = 0.0
        mj.mj_rne(m, d, 0, self.rne)
        m.opt.gravity[:] = g
        return self.rne[self.dadr].copy()

    # ------------------------------------------------------------ control
    def start(self, q_ns: np.ndarray | None = None):
        """(Re)start the controller at the current state, like a fresh osc_set_cartesian_position on the real
        arm: holds the current TCP pose, q_ns = current posture (osc_start) or the configured one."""
        oc = self.ocfg
        self._update()
        if q_ns is not None:
            self.q_ns = np.asarray(q_ns, float).copy()
        elif oc.nullspace_q_mode == "osc_start":
            self.q_ns = self.q
        elif oc.nullspace_q_mode == "fixed":
            if oc.nullspace_q is None:
                raise ValueError("nullspace_q_mode 'fixed' needs nullspace_q")
            self.q_ns = np.asarray(oc.nullspace_q, float)
        else:
            raise ValueError(f"nullspace_q_mode {oc.nullspace_q_mode!r}")
        self.t_ms = 0
        self.interp = PoseInterp(oc.policy_rate, oc.traj_rate)
        self.tau_hist = collections.deque([np.zeros(7)] * (self.plant.tau_lag + 1), maxlen=self.plant.tau_lag + 1)
        self.tau_d = np.zeros(7)
        self.d.ctrl[self.aids] = 0.0
        self.mode = "osc"
        self.desired = None
        self.set_target(self.tcp_pose())

    def set_target(self, T_base_tcp: np.ndarray):
        """New TCP pose goal (4x4, arm base frame), reached by the interpolator over 1 / policy_rate."""
        self._update()
        T_now = self.tcp_pose()
        T = np.asarray(T_base_tcp, dtype=float)
        self.mode = "osc"
        self.interp.reset(self.t_ms, T_now[:3, 3], mat2quat(T_now[:3, :3]), T[:3, 3], mat2quat(T[:3, :3]))
        self.goal = T.copy()

    def set_joint_target(self, q: np.ndarray, q_prev: np.ndarray | None = None, steps: int | None = None):
        """Real joint controller (homing between OSC segments): linear ramp from q_prev (default: current q)
        to q over ``steps`` ms (default 1 / policy_rate), q_d updated every 2 ms, PD at 1 kHz."""
        if self.plant.joint_kp is None:
            raise ValueError("plant has no joint controller gains")
        self.mode = "joint"
        self.jq0 = self.q if q_prev is None else np.asarray(q_prev, float)
        self.jq1 = np.asarray(q, float)
        self.jn = int(steps or round(1000 / self.ocfg.policy_rate))
        self.ji = 0

    def osc_torque(self, p_d, q_d) -> np.ndarray:
        """Franka::osc's torque law at the current state (before rate limit / clamp)."""
        oc = self.ocfg
        q, dq = self.q, self.dq
        T = self.tcp_pose()
        J = self.jacobian()
        M = self.mass_matrix()
        Jp, Jo = J[:3], J[3:]
        p, quat = T[:3, 3], mat2quat(T[:3, :3])
        if np.dot(q_d, quat) < 0:
            quat = -quat
        e_p = p_d - p
        qe = qmul(qconj(q_d), quat)
        e_o = -T[:3, :3] @ qe[1:]
        Minv = np.linalg.inv(M)
        L = pinv_eps(J @ Minv @ J.T)
        Jinv = Minv @ J.T @ L
        N = np.eye(7) - J.T @ Jinv.T
        Lp = pinv_eps(Jp @ Minv @ Jp.T)
        Lo = pinv_eps(Jo @ Minv @ Jo.T)
        e_p = np.where(np.abs(e_p) < oc.pos_deadband, 0.0, e_p)
        e_o = np.where(np.abs(e_o) < oc.ori_deadband, 0.0, e_o)
        f_p = self.Kp @ e_p - self.Kd @ (Jp @ dq)
        f_o = self.Kr @ e_o - self.Kdr @ (Jo @ dq)
        tau = Jp.T @ (Lp @ f_p) + Jo.T @ (Lo @ f_o)
        tau = tau + N @ (oc.nullspace_kp * (self.q_ns - q) - oc.nullspace_kd * dq)
        dmax, dmin = CTRL_Q_MAX - q, q - CTRL_Q_MIN
        if oc.joint_avoidance:
            avoid = np.zeros(7)
            sel = (dmax < 0.25) & (dmax > 0.1)
            avoid[sel] += -AVOID_W[sel] * dmax[sel]
            sel = (dmin < 0.25) & (dmin > 0.1)
            avoid[sel] += AVOID_W[sel] * dmin[sel]
            tau = tau + N @ avoid
        if oc.coriolis:
            tau = tau + self.coriolis()
        tau[(dmax < 0.1) & (tau > 0)] = 0.0
        tau[(dmin < 0.1) & (tau < 0)] = 0.0
        return tau

    def pre_step(self):
        """Controller tick + plant terms for the next 1 ms physics step."""
        m, d = self.m, self.d
        self.t_ms += 1
        self._update()
        if self.mode == "osc":
            p_d, q_d = self.interp.next_step(self.t_ms)
            tau = self.osc_torque(p_d, q_d)
            self.desired = (p_d, q_d)
        else:
            k = self.ji // 2 * 2
            n2 = self.jn // 2 * 2
            qd = self.jq0 + (min(n2, k) / self.jn) * (self.jq1 - self.jq0)
            tau = np.asarray(self.plant.joint_kp) * (qd - self.q) - np.asarray(self.plant.joint_kd) * self.dq
            self.ji += 1
        ref = self.tau_hist[0]
        tau = np.clip(ref + np.clip(tau - ref, -self.rate, self.rate), -self.tau_lim, self.tau_lim)
        self.tau_hist.append(tau)
        self.tau_d = tau
        d.ctrl[self.aids] = tau
        # plant: bias + gravity tilt residual (current kinematics), then stick-slip friction level
        qfrc = self.bias + self.extra_qfrc
        if self.dg is not None:
            mj.mj_jacSubtreeCom(m, d, self.jac_com, self.b1)
            qfrc = qfrc + self.msub * (self.jac_com[:, self.dadr].T @ self.dg)
        d.qfrc_applied[self.dadr] = qfrc
        m.dof_frictionloss[self.dadr] = np.where(np.abs(d.qvel[self.dadr]) < self.stick_vel, self.f_stat, self.f_kin)


# ---------------------------------------------------------------- RCS integration
def _sim_robot_cls():
    from rcs.sim import SimRobot

    return SimRobot


class SimOSCRobot(_sim_robot_cls()):  # type: ignore[misc]
    """rcs.sim.SimRobot whose motion commands run the real FR3 controllers (FrankaOSCArm) instead of
    MuJoCo position servos, so the RCS env stack is the same as on hardware:

      set_cartesian_position(pose)   OSC target (flange pose in the robot frame, as rcs_fr3 Franka with
                                     tcp_offset = identity, which is what the sysid used)
      set_joint_position(q)          the real joint controller's ramp (homing between OSC segments)
      reset() / move_home()          q_home set hard, then a fresh OSC holding it (sim reset semantics)

    The 1 kHz loop is the env's: call ``pre_step()`` before every 1 ms physics step (OSCSimEnv does).
    """

    def __init__(self, sim, ik, cfg, plant: FrankaPlant, ocfg: FrankaOSCConfig | None = None):
        super().__init__(sim, ik, cfg)
        tcp = np.asarray(cfg.tcp_offset.pose_matrix())
        if not np.allclose(tcp, np.eye(4), atol=1e-9):
            raise ValueError("SimOSCRobot runs the OSC on the flange (tcp_offset must be identity, as on the real "
                             "arm under the sysid); convert TCP targets to flange targets above the robot")
        self._sim = sim
        prefix = cfg.joints[0].removesuffix("fr3_joint1")
        names = ArmNames.fr3(prefix, list(cfg.actuators))
        self.osc = FrankaOSCArm(sim.model, sim.data, names, plant, ocfg)
        self._base = sim.model.body(cfg.base).id
        self.osc.start()

    def _base_in_link0(self) -> np.ndarray:
        d = self._sim.data
        T = lambda b: np.block([[d.xmat[b].reshape(3, 3), d.xpos[b][:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])  # noqa: E731
        return np.linalg.inv(T(self.osc.b0)) @ T(self._base)

    def pre_step(self):
        self.osc.pre_step()

    def start_osc(self, q_ns: np.ndarray | None = None):
        """Fresh OSC at the current state (episode start); q_ns per the config's nullspace_q_mode."""
        self.osc.start(q_ns)

    def set_cartesian_position(self, pose):
        self.osc.set_target(self._base_in_link0() @ np.asarray(pose.pose_matrix()))

    def set_joint_position(self, q):
        self.osc.set_joint_target(np.asarray(q, float))

    def reset(self):
        super().reset()  # q_home set hard (also writes it into ctrl)
        self.osc.start()

    def move_home(self):
        q_home = self.get_config().q_home
        if q_home is not None:
            self.set_joints_hard(np.asarray(q_home, float))
            self._sim.data.qvel[self.osc.dadr] = 0.0
        self.osc.start()


# ---------------------------------------------------------------- the same configuration on the real arm
def apply_osc_config(rcfg, ocfg: FrankaOSCConfig):
    """Set an rcs_fr3 FrankaConfig to the controller the sysid was identified under (osc-20hz-v3): async OSC at
    policy_rate on the flange (tcp_offset identity), the YAML's gains and nullspace gains. q_ns is set at each
    OSC start by ``start_real_osc``."""
    from rcs._core.common import Pose

    if not np.allclose(np.asarray(ocfg.tcp_offset), np.eye(4)):
        raise ValueError("the sysid ran the OSC on the flange; tcp_offset must be identity")
    rcfg.async_control = True
    rcfg.policy_rate = int(ocfg.policy_rate)
    rcfg.blocking_move_on_start = False
    rcfg.kp_p = np.asarray(ocfg.kp_p, float)
    rcfg.kp_r = float(ocfg.kp_r)
    rcfg.nullspace_kp = float(ocfg.nullspace_kp)
    rcfg.nullspace_kd = float(ocfg.nullspace_kd)
    rcfg.tcp_offset = Pose()
    if ocfg.nullspace_q_mode == "fixed":
        rcfg.nullspace_q = np.asarray(ocfg.nullspace_q, float)
    return rcfg


def check_real_osc_config(robot, ocfg: FrankaOSCConfig):
    """Refuse to run outside the identified configuration: the connected arm's FrankaConfig and Desk's
    end effector frame (F_T_EE must be identity, else O_T_EE is not the flange)."""
    c = robot.get_config()
    got = {"kp_p": np.asarray(c.kp_p), "kp_r": c.kp_r, "nullspace_kp": c.nullspace_kp, "nullspace_kd": c.nullspace_kd,
           "policy_rate": c.policy_rate, "async_control": c.async_control,
           "tcp_offset": np.asarray(c.tcp_offset.pose_matrix())}
    want = {"kp_p": np.asarray(ocfg.kp_p), "kp_r": ocfg.kp_r, "nullspace_kp": ocfg.nullspace_kp,
            "nullspace_kd": ocfg.nullspace_kd, "policy_rate": ocfg.policy_rate, "async_control": True,
            "tcp_offset": np.eye(4)}
    bad = {k: (got[k], want[k]) for k in want if not np.allclose(got[k], want[k])}
    F_T_EE = np.array(robot.get_state().robot_state.F_T_EE).reshape(4, 4).T
    if not np.allclose(F_T_EE, np.eye(4), atol=1e-6):
        bad["desk_F_T_EE"] = (F_T_EE, np.eye(4))
    if bad:
        raise RuntimeError(f"robot not in the sysid configuration {ocfg.config_version}: {bad}")


def start_real_osc(robot, ocfg: FrankaOSCConfig, warmup_s: float = 0.25):
    """Before the first OSC command of an episode: stop any running controller and, for osc_start, set q_ns to
    the measured posture (Franka::osc reads it when its thread starts). Then start osc() holding the current
    flange pose and wait warmup_s, so the episode's first target meets a running controller (as SimOSCRobot's
    start_osc does). Started by the first target instead, the real arm lagged the sim by ~50 ms on the first
    move of an episode (deploy moves runs, 2026-12-16)."""
    import time

    robot.stop_control_thread()
    if ocfg.nullspace_q_mode == "osc_start":
        c = robot.get_config()
        c.nullspace_q = np.array(robot.get_state().robot_state.q, dtype=float)
        robot.set_config(c)
    if warmup_s > 0:
        robot.set_cartesian_position(robot.get_cartesian_position())
        time.sleep(warmup_s)
