"""Real and sim backends under the frozen configuration (config.py), plus the 20 Hz runner with the
safety watchdog and the sim clearance checker. Shared by every matching script, so that a trajectory
runs identically on both sides: run(backend, trajectory) -> log.

Backend interface:
  read() -> dict          current state (t_robot, q, dq, tau_J, tau_J_d, success_rate, O_T_F)
  start()                 called once before the first command
  command(q)              set the absolute joint target for the next period
  wait_tick()             real: sleep to the next 50 ms tick; sim: no-op (command() advanced the sim)
  stop()                  stop the controller / close the sim
"""

from __future__ import annotations

import collections
import os
import sys
import time

import mujoco as mj
import numpy as np
from config import (
    ARMS,
    CTRL_Q_MAX,
    CTRL_Q_MIN,
    DT,
    FREQ,
    LIMIT_MARGIN,
    MAX_DQ,
    MAX_JOINT_SPEED,
    MAX_TRACK_ERR,
    MIN_CLEARANCE_M,
    REAL,
    HERE,
    q_home,
)
from sim_env import apply_joint_params, SimMatchConfig, arm_joint_ids, arm_state, get_sim, make_sim_env, reset_arms

sys.path.insert(0, str(HERE.parent))

FLANGE_Z = 0.107  # m, link7 -> flange (= MJCF attachment_site = libfranka frame F)
GRIPPER_OPEN = np.array([1.0], dtype=np.float32)


class Abort(RuntimeError):
    pass


def thread_scheduling() -> dict:
    """Scheduling policy of this process's threads, to verify libfranka got SCHED_FIFO."""
    import resource

    out = {"fifo_threads": 0, "max_rt_priority": 0, "n_threads": 0,
           "rlimit_rtprio": resource.getrlimit(resource.RLIMIT_RTPRIO)[0]}
    for tid in os.listdir("/proc/self/task"):
        try:
            pol = os.sched_getscheduler(int(tid))
            prio = os.sched_getparam(int(tid)).sched_priority
        except OSError:
            continue
        out["n_threads"] += 1
        if pol in (os.SCHED_FIFO, os.SCHED_RR):
            out["fifo_threads"] += 1
            out["max_rt_priority"] = max(out["max_rt_priority"], prio)
    return out


def sim_flange_in_base(model: mj.MjModel, data: mj.MjData, arm: str) -> np.ndarray:
    """4x4 pose of the flange (frame F) in the arm's base frame (link0 = libfranka frame O)."""
    l0, l7 = model.body(f"robot{arm}_fr3_link0").id, model.body(f"robot{arm}_fr3_link7").id
    T = lambda b: np.block([[data.xmat[b].reshape(3, 3), data.xpos[b][:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])  # noqa: E731
    T7F = np.eye(4)
    T7F[2, 3] = FLANGE_Z
    return np.linalg.inv(T(l0)) @ T(l7) @ T7F


# ---------------------------------------------------------------- backends
class SimBackend:
    """MuJoCo stand-in for the real arm. Steps physics itself (25 x 2 ms per 20 Hz tick) instead of
    through env.step, so that the actuator setpoint can follow the real controller's linear ramp
    (mcfg.interp) and a constant bias torque can be applied. Without interp it is equivalent to
    env.step: setpoint jumps at the start of the tick, then 50 ms of physics."""

    def __init__(self, arm: str, mcfg: SimMatchConfig | None = None):
        self.mcfg = mcfg or SimMatchConfig()
        self.cfg = {"backend": "sim", **self.mcfg.to_dict()}
        self.arm = arm
        self.other = [a for a in ARMS if a != arm][0]
        self.env = make_sim_env(self.mcfg)
        self.sim = get_sim(self.env)
        m = self.sim.model
        _, _, aids = arm_joint_ids(m, arm)
        self._f0 = m.dof_frictionloss[arm_joint_ids(m, arm)[1]].copy()  # MJCF level, before any switching
        self._act0 = (m.actuator_gainprm[aids].copy(), m.actuator_biasprm[aids].copy(),
                      m.actuator_ctrllimited[aids].copy(), float(m.opt.timestep))
        dadr = arm_joint_ids(m, arm)[1]
        self._solver0 = (m.dof_solref[dadr].copy(), m.dof_solimp[dadr].copy(), int(m.opt.noslip_iterations))
        self.set_params(self.mcfg)
        self.reset(q_home(arm))

    def set_params(self, mcfg: SimMatchConfig):
        """Swap the matching knobs without rebuilding the env (gains, gravcomp and frequency stay)."""
        self.mcfg = mcfg
        self.cfg = {"backend": "sim", **mcfg.to_dict()}
        apply_joint_params(self.sim.model, self.arm, mcfg)
        self._dadr = arm_joint_ids(self.sim.model, self.arm)[1]
        self.f_kin = np.asarray(mcfg.frictionloss, float) if mcfg.frictionloss is not None else self._f0.copy()
        self.sim.model.dof_frictionloss[self._dadr] = self.f_kin
        solref0, solimp0, noslip0 = self._solver0
        self.sim.model.dof_solref[self._dadr] = mcfg.friction_solref if mcfg.friction_solref is not None else solref0
        self.sim.model.dof_solimp[self._dadr] = mcfg.friction_solimp if mcfg.friction_solimp is not None else solimp0
        self.sim.model.opt.noslip_iterations = mcfg.noslip_iterations if mcfg.noslip_iterations is not None else noslip0
        if mcfg.static_ratio is not None:
            self.f_stat = self.f_kin * np.asarray(mcfg.static_ratio, float)
            self.stick_vel = np.broadcast_to(np.asarray(mcfg.stick_vel if mcfg.stick_vel is not None else 1e-3, float), (7,))
        m = self.sim.model
        _, _, aids = arm_joint_ids(m, self.arm)
        gain, bias, lim, ts = self._act0
        if mcfg.torque_ctrl:
            if mcfg.kp is None or not mcfg.interp:
                raise ValueError("torque_ctrl needs kp/kv and interp")
            # the arm's actuators become pure torque motors; gains live in the control law
            m.actuator_gainprm[aids, 0] = 1.0
            m.actuator_biasprm[aids, :3] = 0.0
            m.actuator_ctrllimited[aids] = 0
            m.opt.timestep = mcfg.torque_timestep
            self.kp, self.kd = np.asarray(mcfg.kp, float), np.asarray(mcfg.kv, float)
            self.tau_lim = np.asarray(mcfg.torque_limit, float) if mcfg.torque_limit is not None else np.full(7, np.inf)
        else:
            m.actuator_gainprm[aids], m.actuator_biasprm[aids], m.actuator_ctrllimited[aids] = gain, bias, lim
            m.opt.timestep = ts

    def stick_slip(self):
        """Before each physics step: static friction level for the joints that are (nearly) stopped, and the
        pose-dependent gravity residual of grav_tilt (from the last step's kinematics)."""
        if getattr(self, "_dg", None) is not None:
            import mujoco
            m, d = self.sim.model, self.sim.data
            mujoco.mj_jacSubtreeCom(m, d, self._jac, self._root)
            d.qfrc_applied[self._dadr] = self._bias0 + self._msub * (self._jac[:, self._dadr].T @ self._dg)
        if self.mcfg.static_ratio is None:
            return
        dq = self.sim.data.qvel[self._dadr]
        self.sim.model.dof_frictionloss[self._dadr] = np.where(np.abs(dq) < self.stick_vel, self.f_stat, self.f_kin)

    def _setup_tilt(self):
        m = self.sim.model
        self._dg = None
        if self.mcfg.grav_tilt is None or not np.any(self.mcfg.grav_tilt):
            return
        tx, ty = map(float, self.mcfg.grav_tilt)
        cx, sx, cy, sy = np.cos(tx), np.sin(tx), np.cos(ty), np.sin(ty)
        R = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        g0 = m.opt.gravity.copy()
        self._dg = R @ g0 - g0
        self._root = m.body(f"robot{self.arm}_fr3_link1").id  # everything moved by joint 1
        self._msub = float(m.body_subtreemass[self._root])
        self._jac = np.zeros((3, m.nv))
        self._bias0 = np.asarray(self.mcfg.bias, float) if self.mcfg.bias is not None else np.zeros(7)

    def reset(self, q0: np.ndarray):
        reset_arms(self.env, {self.arm: q0, self.other: q_home(self.other)})
        m, d = self.sim.model, self.sim.data
        _, self.dadr, self.aids = arm_joint_ids(m, self.arm)
        _, _, self.aids_other = arm_joint_ids(m, self.other)
        if self.mcfg.bias is not None:
            d.qfrc_applied[self.dadr] = np.asarray(self.mcfg.bias, dtype=float)
        self._setup_tilt()
        self.goal = np.array(q0, dtype=float)
        self.n_sub = int(round(1.0 / self.mcfg.frequency / m.opt.timestep))
        self.qadr = arm_joint_ids(m, self.arm)[0]
        if self.mcfg.torque_ctrl:
            d.ctrl[self.aids] = 0.0
            # tau_J_d as the robot reports it, newest last: [tau(n - lag), ..., tau(n)]
            self.tau_hist = collections.deque([np.zeros(7)] * (self.mcfg.tau_lag + 1), maxlen=self.mcfg.tau_lag + 1)
            self.tau_d = np.zeros(7)
        self.sim.step(0)

    def start(self):
        pass

    def command(self, q: np.ndarray):
        m, d = self.sim.model, self.sim.data
        q = np.asarray(q, dtype=float)
        d.ctrl[self.aids_other] = q_home(self.other)
        prev, self.goal = self.goal, q
        if self.mcfg.torque_ctrl:
            return self._command_torque(prev, q)
        for i in range(self.n_sub):
            # real: q_d(t) = prev + clip(t / 50 ms) * (q - prev), updated every 2 ms (500 Hz)
            d.ctrl[self.aids] = prev + (i / self.n_sub) * (q - prev) if self.mcfg.interp else q
            self.stick_slip()
            self.sim.step(1)

    def _command_torque(self, prev: np.ndarray, q: np.ndarray):
        """One 20 Hz tick of the real joint controller at 1 kHz (Franka::joint_controller): the
        interpolator updates q_d every 2 ms, the PD runs every 1 ms, limitRate against the reported
        tau_J_d, then TorqueSafetyGuardFn. Coriolis feed-forward and the 0.1 rad joint-limit torque
        cut are left out (<= 0.1 mrad effect in the suite, see §9c.1)."""
        m, d = self.sim.model, self.sim.data
        rate = self.mcfg.tau_rate * m.opt.timestep
        n2 = self.n_sub // 2 * 2
        for i in range(self.n_sub):
            # q_d updates every 2 ms (500 Hz), the PD runs every physics step
            k = i // 2 * 2 if m.opt.timestep < 0.0015 else i
            qd = prev + (min(n2, k) / self.n_sub) * (q - prev)
            tau = self.kp * (qd - d.qpos[self.qadr]) - self.kd * d.qvel[self.dadr]
            ref = self.tau_hist[0]
            tau = np.clip(ref + np.clip(tau - ref, -rate, rate), -self.tau_lim, self.tau_lim)
            self.tau_hist.append(tau)
            self.tau_d = tau
            d.ctrl[self.aids] = tau
            self.stick_slip()
            self.sim.step(1)

    def read(self) -> dict:
        st = arm_state(self.env, self.arm)
        if self.mcfg.torque_ctrl:
            st = {**st, "tau_act": self.tau_d.copy()}
        return {
            "t_robot": float(st["t"]),
            "q": st["q"],
            "dq": st["dq"],
            "tau_J": st["tau_act"],
            # sim analogue of tau_J_d: the position actuator's force (gravcomp is applied separately)
            "tau_J_d": st["tau_act"],
            "success_rate": 1.0,
            "O_T_F": sim_flange_in_base(self.sim.model, self.sim.data, self.arm),
        }

    def wait_tick(self):
        pass

    def stop(self):
        self.env.close()


class RealBackend:
    def __init__(self, arm: str):
        from duo_config import LabFrankaDuoEnv
        from rcs_fr3._core import hw

        rcfg = LabFrankaDuoEnv().config().robot_cfgs[arm]
        rcfg.async_control = REAL["async_control"]
        rcfg.policy_rate = REAL["policy_rate"]
        rcfg.blocking_move_on_start = REAL["blocking_move_on_start"]
        rcfg.kp = np.array(REAL["kp"])
        rcfg.kd = np.array(REAL["kd"])
        rcfg.torque_limit = np.array(REAL["torque_limit"])
        rcfg.allow_high_collision = REAL["allow_high_collision"]
        rcfg.ignore_realtime = REAL["ignore_realtime"]
        self.cfg = {
            "backend": "real",
            "ip": rcfg.ip,
            "kp": list(rcfg.kp),
            "kd": list(rcfg.kd),
            "policy_rate": rcfg.policy_rate,
            "ignore_realtime": rcfg.ignore_realtime,
            "async_control": rcfg.async_control,
        }
        self._configure(rcfg)
        self.robot = hw.Franka(rcfg)
        rs = self.robot.get_state().robot_state
        # what the robot's gravity compensation actually uses, read back at connect time
        self.cfg["robot_state_at_connect"] = {
            "m_ee": rs.m_ee, "F_x_Cee": list(rs.F_x_Cee), "m_load": rs.m_load,
            "m_total": rs.m_total, "F_T_EE": list(rs.F_T_EE), "robot_mode": str(rs.robot_mode),
        }
        self.next_tick = None
        self.started = False

    def _configure(self, rcfg):
        """Hook for subclasses: adjust the FrankaConfig before connecting."""

    def start(self):
        self.next_tick = time.perf_counter()

    def command(self, q: np.ndarray):
        self.robot.set_joint_position(q)
        if not self.started:
            self.started = True
            self.cfg["thread_scheduling"] = thread_scheduling()
            print(f"  threads: {self.cfg['thread_scheduling']}")

    def read(self) -> dict:
        rs = self.robot.get_state().robot_state
        return {
            "t_robot": rs.time,
            "q": np.array(rs.q),
            "dq": np.array(rs.dq),
            "tau_J": np.array(rs.tau_J),
            "tau_J_d": np.array(rs.tau_J_d),
            "success_rate": rs.control_command_success_rate,
            # column-major 4x4 from libfranka; F_T_EE is identity in Desk, so O_T_EE = O_T_F
            "O_T_F": np.array(rs.O_T_EE).reshape(4, 4).T,
        }

    def wait_tick(self):
        self.next_tick += DT
        sleep = self.next_tick - time.perf_counter()
        if sleep > 0:
            time.sleep(sleep)
        else:
            self.next_tick = time.perf_counter()  # late: do not try to catch up

    def stop(self):
        if self.started:
            self.robot.stop_control_thread()

    def recover(self):
        """After a reflex: make sure the controller thread is down, clear the error (no motion).
        The next command() starts a fresh controller at the current q."""
        try:
            self.robot.stop_control_thread()
        except Exception:  # noqa: BLE001 - the thread may already have died with the reflex
            pass
        self.robot.automatic_error_recovery()
        self.started = False
        self.next_tick = None


# ---------------------------------------------------------------- runner
class Runner:
    """Streams absolute joint targets at FREQ, logs every tick, enforces the watchdog."""

    def __init__(self, backend, arm: str, max_dq=MAX_DQ, max_track_err=MAX_TRACK_ERR):
        """max_dq / max_track_err: scalar or per-joint (7,) limits."""
        self.b = backend
        self.arm = arm
        self.max_dq = np.broadcast_to(np.asarray(max_dq, dtype=float), (7,))
        self.max_track_err = np.broadcast_to(np.asarray(max_track_err, dtype=float), (7,))
        self.rows: list[dict] = []
        self.t0 = time.perf_counter()

    def tick(self, target: np.ndarray, phase: str):
        self.b.command(target)
        self.b.wait_tick()
        s = self.b.read()
        self.rows.append({"t_wall": time.perf_counter() - self.t0, "phase": phase, "q_target": np.array(target), **s})
        err = np.abs(s["q"] - target)
        if np.any(err > self.max_track_err):
            j = int(np.argmax(err / self.max_track_err))
            raise Abort(f"tracking error {err[j]:.3f} rad on joint {j + 1} (limit {self.max_track_err[j]:.3f}) in {phase}")
        dq = np.abs(s["dq"])
        if np.any(dq > self.max_dq):
            j = int(np.argmax(dq / self.max_dq))
            raise Abort(f"joint {j + 1} speed {dq[j]:.3f} rad/s (limit {self.max_dq[j]:.3f}) in {phase}")

    def ramp(self, qa: np.ndarray, qb: np.ndarray, phase: str, duration: float | None = None):
        if duration is None:
            duration = np.abs(qb - qa).max() / MAX_JOINT_SPEED
        n = max(1, int(np.ceil(duration * FREQ)))
        for i in range(1, n + 1):
            self.tick(qa + (qb - qa) * i / n, phase)

    def hold(self, q: np.ndarray, seconds: float, phase: str):
        for _ in range(int(round(seconds * FREQ))):
            self.tick(q, phase)

    def begin_at_home(self, start_tol: float):
        """Start the controller at the current q (no jump) and ramp to home."""
        q_now = self.b.read()["q"]
        gap = np.abs(q_now - q_home(self.arm)).max()
        if gap > start_tol:
            raise Abort(f"arm is not at home (max |q - home| = {gap:.3f} rad); run home_arm.py first")
        self.b.start()
        self.tick(q_now, "start")
        self.ramp(q_now, q_home(self.arm), "to_home")


# ---------------------------------------------------------------- sim safety checks
class Checker:
    """Clearance of one arm (link2 onwards) to everything else, with the other arm at home."""

    def __init__(self, arm: str):
        import rcs

        self.arm = arm
        self.env = make_sim_env(SimMatchConfig())
        self.m, self.d = get_sim(self.env).model, get_sim(self.env).data
        m = self.m
        prefixes = (f"robot{arm}_", f"gripper{arm}_", f"{arm}_d405", f"{arm}_wrist")

        def body_is_arm(b):
            while b != 0:
                if m.body(b).name.startswith(prefixes):
                    return True
                b = m.body_parentid[b]
            return False

        collidable = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        # link0 is fixed inside the mount; link1 is a near-cylinder about joint 1's axis that sits
        # ~4 cm from the mount at every pose, so neither says anything about a pose
        fixed = {m.body(f"robot{arm}_{b}").id for b in ("base", "fr3_link0", "fr3_link1")}
        self.own = [g for g in collidable if body_is_arm(m.geom_bodyid[g]) and m.geom_bodyid[g] not in fixed]
        self.others = [g for g in collidable if not body_is_arm(m.geom_bodyid[g])]
        rlim = np.asarray(rcs.ROBOTS[rcs.common.RobotType.FR3].joint_limits)
        self.lo = np.maximum(CTRL_Q_MIN + LIMIT_MARGIN, rlim[0] + 0.02)
        self.hi = np.minimum(CTRL_Q_MAX - LIMIT_MARGIN, rlim[1] - 0.02)
        self.table = self._load_table()

    @staticmethod
    def _load_table():
        """The calibrated table plane (calib.py -> reports/calib.json, sim world frame), or None. The duo
        scene has no table; with one calibrated, every clearance check also keeps the arm above it."""
        import json

        from metrics import REPORT_DIR
        f = REPORT_DIR / "calib.json"
        if not f.exists():
            return None
        rep = json.loads(f.read_text())
        t = [v for k, v in rep.items() if k.startswith("table_from_")]
        if not t:
            return None
        return np.mean([v["point_world"] for v in t], 0), np.mean([v["normal_world"] for v in t], 0)

    def table_distance(self) -> tuple[float, str]:
        """Lowest point of the arm's collision geoms above the table plane (exact for meshes, spheres,
        capsules and boxes; other primitives by their bounding sphere)."""
        p0, n = self.table
        n = n / np.linalg.norm(n)
        m, d = self.m, self.d
        best, name = np.inf, ""
        for g in self.own:
            R, c = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
            t, size = m.geom_type[g], m.geom_size[g]
            h = float(n @ (c - p0))
            if t == mj.mjtGeom.mjGEOM_MESH:
                k = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                dist = h + float(np.min(v @ (R.T @ n)))
            elif t == mj.mjtGeom.mjGEOM_SPHERE:
                dist = h - size[0]
            elif t == mj.mjtGeom.mjGEOM_CAPSULE:
                dist = h - abs(float(R[:, 2] @ n)) * size[1] - size[0]
            elif t == mj.mjtGeom.mjGEOM_BOX:
                dist = h - float(np.abs(R.T @ n) @ size[:3])
            else:
                dist = h - m.geom_rbound[g]
            if dist < best:
                best, name = dist, m.body(m.geom_bodyid[g]).name
        return best, f"{name} <-> table"

    def clearance(self, q: np.ndarray) -> tuple[float, str]:
        other = [a for a in ARMS if a != self.arm][0]
        reset_arms(self.env, {self.arm: q, other: q_home(other)})
        best, pair = np.inf, ""
        fromto = np.zeros(6)
        for g1 in self.own:
            for g2 in self.others:
                dist = mj.mj_geomDistance(self.m, self.d, g1, g2, 0.2, fromto)
                if dist < best:
                    best = dist
                    pair = f"{self.m.body(self.m.geom_bodyid[g1]).name} <-> {self.m.body(self.m.geom_bodyid[g2]).name}"
        if self.table is not None:
            mj.mj_kinematics(self.m, self.d)
            tb = self.table_distance()
            if tb[0] < best:
                best, pair = tb
        return best, pair

    def limits_ok(self, *qs: np.ndarray) -> tuple[bool, str]:
        for qq in qs:
            if np.any(qq < self.lo) or np.any(qq > self.hi):
                bad = np.where((qq < self.lo) | (qq > self.hi))[0] + 1
                return False, f"too close to joint limits on joints {bad.tolist()}"
        return True, ""

    def pose_ok(self, q: np.ndarray, delta: float = 0.0) -> tuple[bool, str]:
        ok, msg = self.limits_ok(q, q + delta, q - delta)
        if not ok:
            return ok, msg
        c, pair = self.clearance(q)
        if c < MIN_CLEARANCE_M:
            return False, f"clearance {c * 100:.1f} cm ({pair})"
        return True, f"clearance {c * 100:.1f} cm"

    def path_ok(self, qa: np.ndarray, qb: np.ndarray, step: float = 0.02) -> tuple[bool, str]:
        n = max(2, int(np.abs(qb - qa).max() / step) + 1)
        worst = (np.inf, "")
        for s in np.linspace(0, 1, n):
            c = self.clearance(qa + s * (qb - qa))
            if c[0] < worst[0]:
                worst = c
        return worst[0] >= MIN_CLEARANCE_M, f"min clearance {worst[0] * 100:.1f} cm ({worst[1]})"

    def close(self):
        self.env.close()


def save_log(path_stem, rows: list[dict], meta: dict, extra: dict | None = None):
    """rows -> <stem>.npz (one array per field) + <stem>_meta.json."""
    import json

    keys = [k for k in rows[0] if k != "phase"] if rows else []
    np.savez(f"{path_stem}.npz", phase=np.array([r["phase"] for r in rows]),
             **{k: np.array([r[k] for r in rows]) for k in keys})
    with open(f"{path_stem}_meta.json", "w") as f:
        json.dump({"meta": meta, **(extra or {})}, f, indent=1, default=lambda o: np.asarray(o).tolist())
