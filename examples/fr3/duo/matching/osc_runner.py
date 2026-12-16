"""Real and sim backends for osc-20hz-v1, and the Cartesian runner with its watchdog (osc_sysid_plan.md §2).

Both backends take two kinds of command:
  command_joint(q)  RCS joint impedance controller (transfers between poses, as in jsc-20hz-v1)
  command_pose(T)   RCS OSC, T = 4x4 flange pose in the arm's base frame (tcp_offset = identity)
Switching kinds stops the running controller; the next one starts fresh at the current state (the OSC's
interpolator starts from the measured pose, so there is no jump), like on the real arm, where
Franka refuses a controller switch without stop_control_thread().

CartRunner extends backends.Runner: joint ticks keep the joint watchdog; pose ticks check
  TCP position / orientation error vs. the commanded target, TCP speed, joint speed as a fraction of
  the position-dependent FR3 limit, drift of every joint from the pose where the OSC phase started
  (nullspace self-motion), and the joint-limit margins of config.py.
Limits come from a sim prediction of the same protocol (limits_from_prediction).
"""

from __future__ import annotations

import time

import numpy as np

from backends import Abort, RealBackend, Runner, SimBackend, thread_scheduling
from config import CTRL_Q_MAX, CTRL_Q_MIN, DT, FREQ, LIMIT_MARGIN, OSC, dq_limit_ratio, q_home
from osc import OSCConfig, PoseInterp, SimOSCBackend, mat2quat, qconj, qmul, quat2mat, slerp
from sim_env import SimMatchConfig

NAN_T = np.full((4, 4), np.nan)
NAN_Q = np.full(7, np.nan)

# watchdog floors / caps applied to 1.5 x the sim prediction
FLOOR = {"pos_err": 0.02, "rot_err": 0.15, "tcp_speed": 0.10, "dq_ratio": 0.25, "q_drift": 0.15}
CAP = {"pos_err": 0.05, "rot_err": 0.30, "tcp_speed": 0.25, "dq_ratio": 0.5, "q_drift": 0.5}


def rot_err(R_d, R) -> np.ndarray:
    """Rotation vector of R_d R^T [rad] (base frame)."""
    q = qmul(mat2quat(R_d), qconj(mat2quat(R)))
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    return np.zeros(3) if s < 1e-12 else 2 * np.arctan2(s, q[0]) * q[1:] / s


def perturb(T0: np.ndarray, channel: str, axis: int, amount: float) -> np.ndarray:
    """T0 moved by amount [m or rad] along / about base axis `axis`."""
    T = T0.copy()
    if channel == "pos":
        T[axis, 3] += amount
    else:
        T[:3, :3] = quat2mat(np.r_[np.cos(amount / 2), np.sin(amount / 2) * np.eye(3)[axis]]) @ T0[:3, :3]
    return T


def interp_pose(Ta: np.ndarray, Tb: np.ndarray, s: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = Ta[:3, 3] + s * (Tb[:3, 3] - Ta[:3, 3])
    qa, qb = mat2quat(Ta[:3, :3]), mat2quat(Tb[:3, :3])
    if np.dot(qa, qb) < 0:
        qb = -qb
    T[:3, :3] = quat2mat(slerp(qa, qb, s))
    return T


# ---------------------------------------------------------------- backends
class SimOSCRunnerBackend(SimOSCBackend):
    """SimOSCBackend that also runs the joint controller (torque level, the joint fit's Kp/Kd + ramp)."""

    def __init__(self, arm: str, mcfg: SimMatchConfig, ocfg: OSCConfig | None = None):
        super().__init__(arm, mcfg, ocfg)
        self.mode = None
        self.cfg["controller_switching"] = "fresh controller at the current state on every switch"

    def reset(self, q0):
        super().reset(q0)
        self.mode = None

    def command_joint(self, q):
        if self.mode != "joint":
            self.goal = self.sim.data.qpos[self.qadr].copy()  # fresh joint controller: ramp from q_now
            self.mode = "joint"
        self.sat = None  # OSC saturation diagnostics do not apply to joint ticks
        SimBackend.command(self, q)  # the joint controller

    def command_pose(self, T):
        if self.mode != "osc":
            self.interp = PoseInterp(self.ocfg.policy_rate, self.ocfg.traj_rate)  # fresh OSC
            if self.ocfg.nullspace_q_mode == "osc_start":
                self.q_ns = self.sim.data.qpos[self.qadr].copy()
            self.mode = "osc"
        SimOSCBackend.command(self, T)

    def read(self) -> dict:
        return {**super().read(), "mode": self.mode or "none"}


class RealOSCBackend(RealBackend):
    """RealBackend (joint controller as in jsc-20hz-v1) plus RCS's OSC under OSC_CONFIG_VERSION (config.py)."""

    def _configure(self, rcfg):
        from rcs import common

        rcfg.kp_p = np.array(OSC["kp_p"])
        rcfg.kp_r = OSC["kp_r"]
        rcfg.nullspace_kp = OSC["nullspace_kp"]
        if not hasattr(rcfg, "nullspace_kd"):
            raise RuntimeError("rcs_fr3 has no FrankaConfig.nullspace_kd: rebuild it (osc-20hz-v2)")
        rcfg.nullspace_kd = OSC["nullspace_kd"]
        rcfg.tcp_offset = common.Pose()
        home = q_home(self.arm_name)
        if not np.allclose(np.asarray(rcfg.nullspace_q), home):
            raise RuntimeError(f"nullspace_q {np.asarray(rcfg.nullspace_q)} is not the duo home {home}: "
                               "rcs_fr3 too old or FrankaDuoEnv changed")
        self.ns_mode = OSC.get("nullspace_q_mode", "fixed")
        self.osc_cfg = {"kp_p": list(rcfg.kp_p), "kp_r": rcfg.kp_r, "nullspace_q": list(rcfg.nullspace_q),
                        "nullspace_q_mode": self.ns_mode, "nullspace_kp": rcfg.nullspace_kp,
                        "nullspace_kd": rcfg.nullspace_kd, "tcp_offset": "identity"}

    def __init__(self, arm: str):
        self.arm_name = arm
        super().__init__(arm)
        self.cfg["osc"] = self.osc_cfg
        F_T_EE = np.array(self.cfg["robot_state_at_connect"]["F_T_EE"]).reshape(4, 4).T
        if not np.allclose(F_T_EE, np.eye(4), atol=1e-6):
            self.stop()
            raise RuntimeError(f"Desk F_T_EE is not identity:\n{F_T_EE}\nO_T_EE would not be the flange")
        self.mode = None

    def _switch(self, mode: str):
        if self.mode is not None and self.mode != mode:
            self.robot.stop_control_thread()
        self.mode = mode

    def command_joint(self, q):
        self._switch("joint")
        RealBackend.command(self, q)

    def command_pose(self, T):
        from rcs import common

        fresh = self.mode != "osc"
        self._switch("osc")
        if fresh and self.ns_mode == "osc_start":
            # Franka::osc() reads m_cfg.nullspace_q when its thread starts, so set it right before
            c = self.robot.get_config()
            c.nullspace_q = np.array(self.robot.get_state().robot_state.q, dtype=float)
            self.robot.set_config(c)
            self.q_ns = np.asarray(c.nullspace_q)
        self.robot.set_cartesian_position(common.Pose(np.ascontiguousarray(T, dtype=float)))
        if not self.started:
            self.started = True
            self.cfg["thread_scheduling"] = thread_scheduling()
            print(f"  threads: {self.cfg['thread_scheduling']}")

    def read(self) -> dict:
        st = super().read()
        return {**st, "O_T_TCP": st["O_T_F"], "mode": self.mode or "none"}

    def recover(self):
        super().recover()
        self.mode = None


# ---------------------------------------------------------------- runner
class CartRunner(Runner):
    def __init__(self, backend, arm: str, limits: dict | None = None):
        super().__init__(backend, arm)
        self.lim = {**FLOOR, **(limits or {})}
        self.q_ref = None
        self.prev_p = None
        # the suite's planning margins (Checker) with 0.02 rad of slack for tracking error
        import rcs

        rlim = np.asarray(rcs.ROBOTS[rcs.common.RobotType.FR3].joint_limits)
        self.lo = np.maximum(CTRL_Q_MIN + LIMIT_MARGIN, rlim[0] + 0.02) - 0.02
        self.hi = np.minimum(CTRL_Q_MAX - LIMIT_MARGIN, rlim[1] - 0.02) + 0.02

    def _row(self, s, phase, q_target, T_target):
        self.rows.append({"t_wall": time.perf_counter() - self.t0, "phase": phase, "mode": s["mode"],
                          "q_target": np.asarray(q_target, float), "T_target": np.asarray(T_target, float),
                          **{k: v for k, v in s.items() if k != "mode"}})

    check_limits = True  # predictions turn this off and flag the predicted path instead (Checker.limits_ok)

    def _limits_check(self, s, phase):
        if not self.check_limits:
            return
        q = s["q"]
        if np.any(q < self.lo) or np.any(q > self.hi):
            bad = (np.where((q < self.lo) | (q > self.hi))[0] + 1).tolist()
            raise Abort(f"joints {bad} outside the joint-limit margins in {phase}")

    def tick(self, target, phase: str):
        """Joint tick (transfers): the joint watchdog of backends.Runner."""
        self.b.command_joint(target)
        self.b.wait_tick()
        s = self.b.read()
        self._row(s, phase, target, NAN_T)
        self.prev_p = s["O_T_TCP"][:3, 3]
        err = np.abs(s["q"] - target)
        if np.any(err > self.max_track_err):
            j = int(np.argmax(err / self.max_track_err))
            raise Abort(f"tracking error {err[j]:.3f} rad on joint {j + 1} in {phase}")
        if np.any(np.abs(s["dq"]) > self.max_dq):
            j = int(np.argmax(np.abs(s["dq"]) / self.max_dq))
            raise Abort(f"joint {j + 1} speed {s['dq'][j]:.3f} rad/s in {phase}")
        self._limits_check(s, phase)

    def osc_begin(self) -> np.ndarray:
        """Start an OSC phase at the current pose: returns the measured flange pose (the anchor) and
        sets the reference for the joint-drift watchdog."""
        s = self.b.read()
        self.q_ref = s["q"].copy()
        return s["O_T_TCP"].copy()

    def tick_pose(self, T, phase: str):
        self.b.command_pose(T)
        self.b.wait_tick()
        s = self.b.read()
        self._row(s, phase, NAN_Q, T)
        Tm = s["O_T_TCP"]
        L = self.lim
        e_p = np.linalg.norm(T[:3, 3] - Tm[:3, 3])
        e_r = np.linalg.norm(rot_err(T[:3, :3], Tm[:3, :3]))
        v = np.linalg.norm(Tm[:3, 3] - self.prev_p) / DT if self.prev_p is not None else 0.0
        self.prev_p = Tm[:3, 3].copy()
        dqr = np.abs(dq_limit_ratio(s["q"], s["dq"]))
        drift = np.abs(s["q"] - self.q_ref)
        if e_p > L["pos_err"]:
            raise Abort(f"TCP position error {e_p * 1e3:.1f} mm (limit {L['pos_err'] * 1e3:.1f}) in {phase}")
        if e_r > L["rot_err"]:
            raise Abort(f"TCP orientation error {e_r:.3f} rad (limit {L['rot_err']:.3f}) in {phase}")
        if v > L["tcp_speed"]:
            raise Abort(f"TCP speed {v:.3f} m/s (limit {L['tcp_speed']:.3f}) in {phase}")
        if dqr.max() > L["dq_ratio"]:
            j = int(dqr.argmax())
            raise Abort(f"joint {j + 1} at {dqr[j]:.2f} of its velocity limit (limit {L['dq_ratio']:.2f}) in {phase}")
        if drift.max() > L["q_drift"]:
            j = int(drift.argmax())
            raise Abort(f"joint {j + 1} drifted {drift[j]:.3f} rad from the OSC start (limit {L['q_drift']:.3f}) in {phase}")
        self._limits_check(s, phase)

    def pose_hold(self, T, seconds: float, phase: str):
        for _ in range(int(round(seconds * FREQ))):
            self.tick_pose(T, phase)

    def pose_ramp(self, Ta, Tb, phase: str, duration: float):
        n = max(1, int(np.ceil(duration * FREQ)))
        for i in range(1, n + 1):
            self.tick_pose(interp_pose(Ta, Tb, i / n), phase)


def prediction_peaks(rows: list[dict]) -> dict:
    """Peaks of the watchdog quantities over the OSC ticks of a (sim) run."""
    pk = {k: 0.0 for k in FLOOR}
    prev, q_ref, prev_mode = None, None, None
    for r in rows:
        Tm = r["O_T_TCP"]
        if r["mode"] == "osc":
            if prev_mode != "osc":
                q_ref = r["q"]  # approximately the anchor (first OSC tick)
            T = r["T_target"]
            pk["pos_err"] = max(pk["pos_err"], float(np.linalg.norm(T[:3, 3] - Tm[:3, 3])))
            pk["rot_err"] = max(pk["rot_err"], float(np.linalg.norm(rot_err(T[:3, :3], Tm[:3, :3]))))
            if prev is not None:
                pk["tcp_speed"] = max(pk["tcp_speed"], float(np.linalg.norm(Tm[:3, 3] - prev) / DT))
            pk["dq_ratio"] = max(pk["dq_ratio"], float(np.abs(dq_limit_ratio(r["q"], r["dq"])).max()))
            pk["q_drift"] = max(pk["q_drift"], float(np.abs(r["q"] - q_ref).max()))
        prev, prev_mode = Tm[:3, 3], r["mode"]
    return pk


def limits_from_prediction(pk: dict, cap: dict | None = None) -> dict:
    cap = cap or CAP
    return {k: float(min(cap[k], max(FLOOR[k], 1.5 * pk[k]))) for k in FLOOR}
