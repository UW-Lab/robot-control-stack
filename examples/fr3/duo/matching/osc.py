"""RCS's real OSC (rcs_fr3 Franka::osc, async mode) re-implemented on the MuJoCo plant (§10 of the plan).

SimOSCBackend runs, every 1 ms physics step, the same control law as the real 1 kHz controller:

  pose target: LinearPoseTrajInterpolator, a linear / slerp ramp from the PREVIOUS GOAL to the new goal
               over 1 / policy_rate, updated every 2 ms (500 Hz) with the same timing quirks
  M          = rigid-body mass matrix (MuJoCo's qM minus the dof armature; libfranka's model has no
               rotor inertia) + residual mass 0.1 / 0.5 / 0.5 on J5-7
  e_p        = p_d - p,  e_o = -R * vec(q_d^-1 * q) (about theta / 2), deadbands 1e-4 m and 5e-3
  tau        = Jp^T Lp (Kp e_p - Kd Jp dq) + Jo^T Lo (Kr e_o - Kdr Jo dq)          Kd = 2 sqrt(Kp)
             + N kp_ns (q_ns - q) + N * joint-limit avoidance + Coriolis
  then the torque cut within 0.1 rad of the controller's limit table, franka::limitRate against the
  reported tau_J_d (SimMatchConfig.tau_rate / tau_lag, the effective rate from the joint fit) and the
  87/12 Nm clamp.
Lp, Lo, L = PInverse (SVD, singular values < 2.5e-4 dropped) of J M^-1 J^T blocks;
N = I - J^T (M^-1 J^T L)^T. Gravity is compensated by the plant (gravcomp), like libfranka.

The plant (frictionloss, damping, armature, bias torque) is whatever SimMatchConfig says, normally the
joint fit (fit.fitted_cfg). The frame is the TCP = flange * tcp_offset (matching: identity, flange).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import mujoco as mj
import numpy as np

from backends import FLANGE_Z, SimBackend
from config import CTRL_Q_MAX, CTRL_Q_MIN, FREQ, q_home
from sim_env import SimMatchConfig

# deoxys' single-arm posture, hardcoded in Franka::osc before nullspace_q became configurable
DEOXYS_NULLSPACE_Q = [0.09017809387254755, -0.9824203501652151, 0.030509718397568178, -2.694229634937343,
                      0.057700675144720104, 1.860298714876101, 0.8713759453244422]


@dataclass
class OSCConfig:
    """Real controller settings (FrankaConfig) and the sim-only modelling choices."""

    kp_p: list[float] = field(default_factory=lambda: [150.0, 150.0, 150.0])
    kp_r: float = 250.0
    policy_rate: int = FREQ
    traj_rate: int = 500
    residual_mass: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.1, 0.5, 0.5])
    nullspace_q: list[float] | None = None  # None: the arm's duo home (FrankaDuoEnv); DEOXYS_NULLSPACE_Q: old default
    nullspace_q_mode: str = "fixed"  # "fixed": nullspace_q; "osc_start": the joint posture at each OSC start (v3)
    nullspace_kp: float = 1.0
    nullspace_kd: float = 0.0  # tau += N (kp (q_ns - q) - kd dq); 0 = osc-20hz-v1 (no damping)
    pos_deadband: float = 1e-4  # [m]
    ori_deadband: float = 5e-3  # on the quaternion vector part, ~10 mrad of rotation
    joint_avoidance: bool = True
    coriolis: bool = True
    tcp_offset: list[list[float]] = field(default_factory=lambda: np.eye(4).tolist())  # flange -> TCP
    # sim-only: does the controller's mass matrix include the plant's dof armature? The real one uses
    # libfranka's rigid-body model, so False; True makes the controller's M the exact plant M (ideal check)
    ctrl_mass_armature: bool = False
    # sim-only: "decoupled" = RCS (separate translation / rotation apparent-mass blocks, so the two
    # channels stay dynamically coupled); "full" = textbook OSC with the full 6x6 Lambda (ideal check)
    lambda_mode: str = "decoupled"

    def to_dict(self) -> dict:
        return asdict(self)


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
    mj.mju_mat2Quat(q, np.ascontiguousarray(R).reshape(9))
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


class SimOSCBackend(SimBackend):
    """SimBackend whose command() takes a 4x4 TCP pose target in the arm's base frame (libfranka O)
    and runs RCS's OSC on it for one 1 / FREQ tick. reset(q0) also restarts the controller, like
    stop_control_thread() + a fresh osc_set_cartesian_position() on the real arm."""

    def __init__(self, arm: str, mcfg: SimMatchConfig, ocfg: OSCConfig | None = None):
        if not mcfg.torque_ctrl:
            raise ValueError("SimOSCBackend needs a torque_ctrl SimMatchConfig (1 ms physics, motor actuators)")
        self.ocfg = ocfg or OSCConfig()
        super().__init__(arm, mcfg)
        self.cfg["osc"] = self.ocfg.to_dict()

    # ------------------------------------------------------------ setup
    def reset(self, q0: np.ndarray):
        super().reset(q0)
        m = self.sim.model
        oc = self.ocfg
        self.b0 = m.body(f"robot{self.arm}_fr3_link0").id
        self.b7 = m.body(f"robot{self.arm}_fr3_link7").id
        self.T7F = np.eye(4)
        self.T7F[2, 3] = FLANGE_Z
        self.TFT = np.asarray(oc.tcp_offset, dtype=float)
        self.Kp = np.diag(oc.kp_p)
        self.Kd = np.diag(2.0 * np.sqrt(oc.kp_p))
        self.Kr = np.eye(3) * oc.kp_r
        self.Kdr = np.eye(3) * 2.0 * np.sqrt(oc.kp_r)
        if oc.nullspace_q_mode == "osc_start":
            self.q_ns = np.asarray(q0, dtype=float).copy()  # a replay segment starts its OSC at q0
        elif oc.nullspace_q_mode == "fixed":
            self.q_ns = np.asarray(oc.nullspace_q if oc.nullspace_q is not None else q_home(self.arm), dtype=float)
        else:
            raise ValueError(f"nullspace_q_mode {oc.nullspace_q_mode!r}")
        self.residual = np.diag(oc.residual_mass)
        self.avoid_w = np.array([1.0, 1, 1, 1, 1, 10, 10])
        self.Mfull = np.zeros((m.nv, m.nv))
        self.jacp, self.jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self.rne = np.zeros(m.nv)
        self.t_ms = 0
        self.interp = PoseInterp(oc.policy_rate, oc.traj_rate)
        self.desired = None
        self._update()

    # ------------------------------------------------------------ model quantities at the current state
    def _update(self):
        """Kinematics, mass matrix and Coriolis for the current qpos / qvel (as the real controller
        reads them from robot_state at the start of its 1 kHz tick)."""
        m, d = self.sim.model, self.sim.data
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_crb(m, d)  # inertia matrix, includes dof_armature
        mj.mj_comVel(m, d)

    def tcp_pose(self) -> np.ndarray:
        d = self.sim.data
        T = lambda b: np.block([[d.xmat[b].reshape(3, 3), d.xpos[b][:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])  # noqa: E731
        self.T0 = T(self.b0)
        self.TW_tcp = T(self.b7) @ self.T7F @ self.TFT
        return np.linalg.inv(self.T0) @ self.TW_tcp

    def jacobian(self) -> np.ndarray:
        """6x7 geometric Jacobian of the TCP point, in the base frame (= libfranka zeroJacobian)."""
        m, d = self.sim.model, self.sim.data
        mj.mj_jac(m, d, self.jacp, self.jacr, self.TW_tcp[:3, 3], self.b7)
        R0t = self.T0[:3, :3].T
        return np.vstack([R0t @ self.jacp[:, self.dadr], R0t @ self.jacr[:, self.dadr]])

    def mass_matrix(self) -> np.ndarray:
        m, d = self.sim.model, self.sim.data
        mj.mj_fullM(m, d, self.Mfull)
        M = self.Mfull[np.ix_(self.dadr, self.dadr)].copy()
        if not self.ocfg.ctrl_mass_armature:
            M -= np.diag(m.dof_armature[self.dadr])
        return M + self.residual

    def coriolis(self) -> np.ndarray:
        m, d = self.sim.model, self.sim.data
        g = m.opt.gravity.copy()
        m.opt.gravity[:] = 0.0
        mj.mj_rne(m, d, 0, self.rne)
        m.opt.gravity[:] = g
        return self.rne[self.dadr].copy()

    # ------------------------------------------------------------ control
    def control_torque(self, p_d, q_d) -> np.ndarray:
        """One evaluation of Franka::osc's torque law at the current state (before rate limit / clamp)."""
        oc = self.ocfg
        d = self.sim.data
        q, dq = d.qpos[self.qadr].copy(), d.qvel[self.dadr].copy()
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
        if oc.lambda_mode == "full":
            tau = J.T @ (L @ np.r_[f_p, f_o])
        else:
            tau = Jp.T @ (Lp @ f_p) + Jo.T @ (Lo @ f_o)
        tau = tau + N @ (oc.nullspace_kp * (self.q_ns - q) - oc.nullspace_kd * dq)
        dmax, dmin = CTRL_Q_MAX - q, q - CTRL_Q_MIN
        if oc.joint_avoidance:
            avoid = np.zeros(7)
            sel = (dmax < 0.25) & (dmax > 0.1)
            avoid[sel] += -self.avoid_w[sel] * dmax[sel]
            sel = (dmin < 0.25) & (dmin > 0.1)
            avoid[sel] += self.avoid_w[sel] * dmin[sel]
            tau = tau + N @ avoid
        if oc.coriolis:
            tau = tau + self.coriolis()
        tau[(dmax < 0.1) & (tau > 0)] = 0.0
        tau[(dmin < 0.1) & (tau < 0)] = 0.0
        return tau

    def command(self, T_target: np.ndarray):
        """Set the TCP pose target (4x4, base frame) and simulate one 1 / FREQ tick at 1 ms."""
        m, d = self.sim.model, self.sim.data
        d.ctrl[self.aids_other] = q_home(self.other)
        T_target = np.asarray(T_target, dtype=float)
        self._update()
        T_now = self.tcp_pose()
        self.interp.reset(self.t_ms, T_now[:3, 3], mat2quat(T_now[:3, :3]), T_target[:3, 3], mat2quat(T_target[:3, :3]))
        rate = self.mcfg.tau_rate * m.opt.timestep
        raw_pk, n_rate, n_clamp = np.zeros(7), 0, 0
        for _ in range(self.n_sub):
            self.t_ms += 1
            self._update()
            p_d, q_d = self.interp.next_step(self.t_ms)
            tau = self.control_torque(p_d, q_d)
            ref = self.tau_hist[0]
            raw_pk = np.maximum(raw_pk, np.abs(tau))
            lim = ref + np.clip(tau - ref, -rate, rate)
            n_rate += bool(np.any(lim != tau))
            n_clamp += bool(np.any(np.abs(lim) > self.tau_lim))
            tau = np.clip(lim, -self.tau_lim, self.tau_lim)
            self.tau_hist.append(tau)
            self.tau_d = tau
            d.ctrl[self.aids] = tau
            self.stick_slip()
            self.sim.step(1)
        self.desired = (p_d.copy(), q_d.copy())
        # saturation diagnostics of this tick (sim only): peak |tau| before rate limit / clamp, and the
        # fraction of its 1 ms steps where the rate limit / the 87/12 Nm clamp was active
        self.sat = {"tau_raw_peak": raw_pk, "rate_lim_frac": n_rate / self.n_sub, "clamp_frac": n_clamp / self.n_sub}

    def read(self) -> dict:
        st = super().read()
        self._update()
        st["O_T_TCP"] = self.tcp_pose()
        st.update(getattr(self, "sat", None) or {"tau_raw_peak": np.zeros(7), "rate_lim_frac": 0.0, "clamp_frac": 0.0})
        if self.desired is not None:
            st["p_d"], st["quat_d"] = self.desired
        return st


def current_ocfg() -> dict:
    """OSCConfig overrides of the controller config the real runs use now (config.OSC)."""
    from config import OSC

    return {"kp_p": list(OSC["kp_p"]), "kp_r": OSC["kp_r"], "nullspace_kp": OSC["nullspace_kp"],
            "nullspace_kd": OSC.get("nullspace_kd", 0.0), "nullspace_q_mode": OSC.get("nullspace_q_mode", "fixed")}


def ocfg_from_meta(meta: dict) -> OSCConfig:
    """The controller settings a real log ran with (run_metadata()["osc"] / backend_cfg["osc"]); logs from
    before nullspace_kd existed are osc-20hz-v1, i.e. kd = 0; before nullspace_q_mode, the target was the
    fixed duo home (v1, v2)."""
    m = meta.get("meta", meta)
    o = (m.get("backend_cfg") or {}).get("osc") or m.get("osc") or {}
    return OSCConfig(kp_p=list(o.get("kp_p", [150.0] * 3)), kp_r=float(o.get("kp_r", 250.0)),
                     nullspace_kp=float(o.get("nullspace_kp", 1.0)), nullspace_kd=float(o.get("nullspace_kd", 0.0)),
                     nullspace_q_mode=str(o.get("nullspace_q_mode", "fixed")))


def osc_cfg(arm: str, **plant) -> SimMatchConfig:
    """The joint fit's plant with the torque-level controller at the fitted effective rate limit."""
    import json

    from fit import fitted_cfg
    from metrics import REPORT_DIR

    rate = json.loads((REPORT_DIR / "fit_lag.json").read_text())["chosen"]
    c = fitted_cfg(arm, tau_rate=rate["tau_rate"], tau_lag=rate["tau_lag"])
    return SimMatchConfig(**{**c.__dict__, **plant}) if plant else c
