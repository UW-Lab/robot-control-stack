"""Code-as-policy harness for the duo: a policy module drives both arms at 20 Hz through the real arms' OSC
(the fitted plant, rcs.sim.franka_osc) and sees what the real rig would see. No robot.

A policy is a Python file defining

    class Policy:
        def __init__(self, info: dict): ...        # once, before the first step
        def act(self, obs: dict) -> dict: ...      # every 50 ms (sim time stops while it runs)

info (static, world frame = the duo base frame, metres / radians / seconds):
  dt                         0.05
  head                       {"K": 3x3, "width", "height", "T_world_cam": 4x4 (OpenCV: x right, y down, z forward),
                              "fps", "latency_s" (nominal; frames carry their capture time)}
  table_plane                {"point": 3, "normal": 3}  (the desk top, touched with the fingertips)
  objects                    the task's object facts (measured by hand), e.g. {"baseball": {"radius", "mass"}}
  arms[arm]                  {"T_flange_tcp": 4x4 (TCP = pad centre with the gripper fully open),
                              "closing_axis_tcp": 3 (unit, TCP frame), "pad_centre_vs_opening":
                              [[opening_m, x, y, z in the TCP frame], ...], "fingertip_below_pad_centre_m":
                              [[opening_m, drop], ...], "gripper_max_opening_m", "q_limits": 7x2}
  limits                     {"tcp_speed_m_s", "tcp_rot_speed_rad_s", "joint_speed_rad_s", "min_arm_clearance_m",
                              "joint_margin_rad", "gripper_latency_s" (command until the fingers start
                              moving), "gripper": {"dead_time_s", "speed_m_s", "accel_m_s2"} per
                              direction (close/open), measured on the real Robotiq at its speed 150}
  fk(arm, q) -> T_world_tcp, ik(arm, T_world_tcp, q_seed=None) -> (q, err_m), clearance(q_left, q_right) -> m
                             (robot model only: same on the real rig)

obs (every step):
  t                          seconds since reset
  head                       latest frame that has arrived: {"t_capture", "depth" (H x W float32 m, 0 = none),
                              "rgb" (H x W x 3 uint8), "robot_depth" (H x W: depth of the robot alone at the
                              frame's joint angles, from the calibrated robot model; 0 = no robot)}
  arms[arm]                  {"q", "dq", "tcp" (4x4 world, measured), "gripper_opening_m", "gripper_moving",
                              "object_detected"}

action (any subset; omitted = keep the last command):
  {arm: {"tcp": 4x4 world TCP target}}       OSC target (Cartesian, 20 Hz stream; ~2 Hz closed loop)
  {arm: {"q": 7 joint target}}               joint move (ramped at limits.joint_speed_rad_s; the OSC restarts
                                             at the reached pose on the next "tcp")
  {arm: {"gripper": opening_m | "close" | "open"}}   Robotiq (50 N; "close" grasps). Moves like the real one:
                                             starts ~16-24 ms after the command, then ~0.15 m/s (pad gap);
                                             85 mm -> a 70.65 mm ball takes ~155 ms (limits.gripper)
  {"done": True}                             end the episode (the grader holds 1 s more)
  {"debug_points": [3-vectors]}              drawn on the head view of the video

Commanded TCP motion is clipped to the speed limits (relative to the previous command); the episode aborts
(failure) on contact between the arms or with the mount, arm clearance below the limit, a joint within the
margin of its limit, or a gripper/arm part pressing into the desk.

Task graders live here too (TASKS). Run:

    python policy_env.py <policy.py> runs/<run>/props.xml --inputs runs/<run>/inputs --task nudge_catch
        [--seed 0] [--mu-roll 0.0005] [--video out.mp4] [--out result.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import pick_sim as P  # noqa: E402
import scene  # noqa: E402
from plan_check import Clearance  # noqa: E402
from task_scene import RobotiqProfile, _arm_of, _under, build, gap_ctrl  # noqa: E402

HERE = Path(__file__).resolve().parent
SYSID = HERE.parent / "sysid" / os.environ.get("POLICY_ENV_SYSID", "fr3_duo_osc_fit-osc-v2.2.yaml")
DT = 0.05
CAM_W, CAM_H, CAM_FPS = 640, 360, 30.0
LIMITS = {"tcp_speed_m_s": 0.5, "tcp_rot_speed_rad_s": 1.8, "joint_speed_rad_s": 0.5, "min_arm_clearance_m": 0.03,
          "joint_margin_rad": 0.05,
          "gripper_latency_s": RobotiqProfile.DEAD_S["close"],  # command -> fingers start (see "gripper")
          "gripper": {k: {"dead_time_s": RobotiqProfile.DEAD_S[k], "speed_m_s": RobotiqProfile.V[k] / 1e3,
                          "accel_m_s2": RobotiqProfile.A[k] / 1e3} for k in ("close", "open")}}
DESK_PRESS_MM = 3.0  # gripper / arm geoms deeper than this into the desk abort the episode
T_MAX = 25.0


def _desk_body(m) -> int:
    """The desk: a props body named *worktop/*desk/*table, else the largest fixed props body (by geom box volume)."""
    props = [b for b in range(m.nbody) if m.body(b).name.startswith("props_")]
    named = [b for b in props if m.body(b).name.endswith(("worktop", "desk", "table"))]
    if named:
        return named[0]
    fixed = [b for b in props if m.body_jntnum[b] == 0 and m.body_parentid[b] == 0]
    geoms = lambda b: range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
    return max(fixed, key=lambda b: sum(float(np.prod(2 * m.geom_aabb[g, 3:])) for g in geoms(b)))


class DuoPolicyEnv:
    def __init__(self, props, inputs, ball="baseball", params=None, seed=0, cam_noise=0.004, cam_latency=0.07,
                 video: Path | None = None, camera: bool = True):
        from rcs.sim.franka_osc import ArmNames, FrankaOSCArm, load_sysid
        meta = json.loads((Path(inputs) / "meta.json").read_text())
        self.model, self.data, self.ball = build(props, meta, ball, dict(params or {}))
        m, d = self.model, self.data
        self.rng = np.random.default_rng(seed)
        self.cam_noise, self.cam_latency = cam_noise, cam_latency
        self.bid = m.body(self.ball).id
        self.gid = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == self.bid and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE)
        self.r = float(m.geom_size[self.gid][0])
        self.gact = {a: m.actuator(f"gripper{a}_fingers_actuator").id for a in ("left", "right")}
        for a in ("left", "right"):
            d.ctrl[self.gact[a]] = 0.0
        self.ids = {a: P._arm_ids(m, a) for a in ("left", "right")}
        self.osc = {}
        for a in ("left", "right"):
            plant, ocfg = load_sysid(SYSID, a)
            acts = [m.actuator(i).name for i in range(m.nu) if m.actuator(i).name.startswith(f"robot{a}_")][:7]
            self.osc[a] = FrankaOSCArm(m, d, ArmNames.fr3(f"robot{a}_", acts), plant, ocfg)
        # head camera: props in geom group 4 (hidden in the robot-only render), the camera's own housing in 5
        for name in ("head_zed_mini", "duo_mount_base"):
            root = m.body(name).id
            m.geom_group[np.isin(m.geom_bodyid, [b for b in range(m.nbody) if _under(m, b, root)])] = 5
        props_g = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("props_")]
        m.geom_group[props_g] = 4
        # camera=False: no renderer (the Isaac backend uses this env as its kinematic / contact mirror)
        self.cam = mujoco.Renderer(m, CAM_H, CAM_W) if camera else None
        self.opt_full, self.opt_robot = mujoco.MjvOption(), mujoco.MjvOption()
        self.opt_full.geomgroup[:] = [1, 1, 1, 1, 1, 0]
        self.opt_robot.geomgroup[:] = [1, 1, 1, 1, 0, 0]
        fpx = 0.5 * CAM_H / np.tan(np.radians(m.cam_fovy[m.camera("head").id]) / 2)
        self.K = np.array([[fpx, 0, CAM_W / 2], [0, fpx, CAM_H / 2], [0, 0, 1]])
        self.arm_body = np.array([_arm_of(m, b) for b in range(m.nbody)])
        self.desk_body = _desk_body(m)
        self.mount = {b for b in range(m.nbody) if m.body(b).name.startswith(("duo_mount", "head_zed"))}
        self.pads = {a: [g for s in ("left", "right") for g in P._pad_geoms(m, a, s)] for a in ("left", "right")}
        self.clear = {a: Clearance(m, d, a) for a in ("left", "right")}
        self.kd = mujoco.MjData(m)  # kinematics scratch for the helpers
        self.video = video
        self.rec = None
        if video:
            from stack_sim import Recorder
            self.rec = Recorder(m, d, d.xpos[self.bid] + [0, 0.08, 0])
            self.rec.opt.geomgroup[4] = 1
            self.rec.side.distance, self.rec.side.azimuth, self.rec.side.elevation = 0.75, 180.0, -25.0
            f_rec = 0.5 * self.rec.r.height / np.tan(np.radians(m.cam_fovy[m.camera("head").id]) / 2)
            self.K_rec = np.array([[f_rec, 0, self.rec.r.width / 2], [0, f_rec, self.rec.r.height / 2], [0, 0, 1]])

    # ------------------------------------------------------------ frames
    def _T(self, b):
        return scene.T_of(self.data.xpos[b], self.data.xmat[b])

    def _flange(self, d, arm):
        T = scene.T_of(d.xpos[self.osc[arm].b7], d.xmat[self.osc[arm].b7])
        return T @ self.osc[arm].T7F

    def _tcp_meas(self, arm):
        return self._flange(self.data, arm) @ self.T_FT[arm]

    def _base(self, arm):
        return self._T(self.osc[arm].b0)

    # ------------------------------------------------------------ helpers handed to the policy
    def fk(self, arm, q):
        kd = self.kd
        kd.qpos[:] = self.data.qpos
        kd.qpos[self.ids[arm][0]] = q
        mujoco.mj_kinematics(self.model, kd)
        mujoco.mj_comPos(self.model, kd)  # mj_jac (ik) needs the com-based quantities, not just the poses
        return self._flange(kd, arm) @ self.T_FT[arm]

    def ik(self, arm, T_world_tcp, q_seed=None, iters=300):
        """Damped least squares on the TCP pose (position + orientation), joint limits clamped."""
        m, kd = self.model, self.kd
        q = np.array(self.data.qpos[self.ids[arm][0]] if q_seed is None else q_seed, float)
        lo, hi = self.q_lim[arm][:, 0], self.q_lim[arm][:, 1]
        T_goal = np.asarray(T_world_tcp, float)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        dofs = self.ids[arm][1]
        b7 = self.osc[arm].b7
        err = np.inf
        for _ in range(iters):
            T = self.fk(arm, q)
            ep = T_goal[:3, 3] - T[:3, 3]
            Re = T_goal[:3, :3] @ T[:3, :3].T
            eo = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
            err = float(np.linalg.norm(ep))
            if err < 1e-4 and np.linalg.norm(eo) < 1e-3:
                break
            mujoco.mj_jac(m, kd, jp, jr, T[:3, 3], b7)
            J = np.vstack([jp[:, dofs], jr[:, dofs]])
            e = np.concatenate([ep, eo])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
        T = self.fk(arm, q)
        Re = T_goal[:3, :3] @ T[:3, :3].T
        err = float(np.linalg.norm(T_goal[:3, 3] - T[:3, 3])) + 0.1 * float(np.arccos(np.clip((np.trace(Re) - 1) / 2, -1, 1)))
        return q, err

    def clearance_q(self, q_left, q_right):
        return float(self.clear["left"].at(np.asarray(q_left, float), np.asarray(q_right, float))[0])

    # ------------------------------------------------------------ episode
    def reset(self):
        m, d = self.model, self.data
        from rcs.sim.franka_osc import CTRL_Q_MAX, CTRL_Q_MIN
        self.q_lim = {a: np.column_stack([CTRL_Q_MIN, CTRL_Q_MAX]) for a in ("left", "right")}
        # the arm actuators are torque motors now: the OSC must run from the first step (holding the start pose)
        for a in ("left", "right"):
            self.osc[a].start()
        for _ in range(500):
            for a in ("left", "right"):
                self.osc[a].pre_step()
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        # TCP = pad centre with the gripper fully open, flange orientation
        self.T_FT = {}
        info_arms = {}
        for a in ("left", "right"):
            F = self._flange(d, a)
            pc = d.geom_xpos[self.pads[a]].mean(0)
            T = np.eye(4)
            T[:3, 3] = (np.linalg.inv(F) @ np.append(pc, 1))[:3]
            self.T_FT[a] = T
            info_arms[a] = {"T_flange_tcp": T.tolist(), "q_limits": self.q_lim[a].tolist(),
                            "gripper_max_opening_m": 0.085}
        self._gripper_table(info_arms)
        self.info = {"dt": DT,
                     "head": {"K": self.K.tolist(), "width": CAM_W, "height": CAM_H, "fps": CAM_FPS,
                              "latency_s": self.cam_latency,
                              "T_world_cam": scene.camera_pose_cv(m, d, "head").tolist()},
                     "table_plane": {"point": scene.load_table_plane()["point_world"],
                                     "normal": scene.load_table_plane()["normal_world"]},
                     "objects": {self.ball.removeprefix("props_"): {"radius": self.r, "mass": float(m.body_mass[self.bid])}},
                     "arms": info_arms, "limits": dict(LIMITS),
                     "fk": self.fk, "ik": self.ik, "clearance": self.clearance_q}
        self.t0 = d.time
        self.cmd = {a: {"mode": "osc", "tcp": self._tcp_meas(a), "q": None} for a in ("left", "right")}
        self.grip = RobotiqProfile(m, d, self.gact)
        self.frames, self.next_cap = [], d.time
        self.latest = None
        self.debug_points = []
        self.log = {"ball": [], "abort": None, "clipped_steps": 0, "act_ms": [], "events": []}
        self._capture()
        if self.frames:
            self.frames[0]["arrive"] = d.time  # the episode starts with a frame in hand (never obs["head"] = None)
        self.next_cap = d.time + 1.0 / CAM_FPS
        return self._obs()

    def _gripper_table(self, info_arms):
        """Pad centre and fingertip drop vs opening (sim, ball out of the way), in the TCP frame."""
        m = self.model
        for a in ("left", "right"):
            d2 = mujoco.MjData(m)
            d2.qpos[:] = self.data.qpos
            d2.ctrl[:] = 0.0  # arm torque motors off; the arms are held kinematically below
            j = m.body_jntadr[self.bid]
            ball_q = slice(m.jnt_qposadr[j], m.jnt_qposadr[j] + 7)
            ball_v = slice(m.jnt_dofadr[j], m.jnt_dofadr[j] + 6)
            d2.qpos[m.jnt_qposadr[j] + 2] += 1.0
            ball_away = d2.qpos[ball_q].copy()
            q_all = {b: d2.qpos[self.ids[b][0]].copy() for b in ("left", "right")}
            rows, drops = [], []
            for w in np.linspace(0.085, 0.0, 9):
                d2.ctrl[self.gact[a]] = gap_ctrl(w * 1e3)
                for _ in range(400):
                    for b in ("left", "right"):
                        d2.qpos[self.ids[b][0]] = q_all[b]
                        d2.qvel[self.ids[b][1]] = 0
                    d2.qpos[ball_q] = ball_away  # pinned 1 m up, out of the way (it would fall back)
                    d2.qvel[ball_v] = 0
                    mujoco.mj_step(m, d2)
                F = self._flange(d2, a)
                T = F @ self.T_FT[a]
                pc = d2.geom_xpos[self.pads[a]].mean(0)
                gl, gr = (d2.geom_xpos[P._pad_geoms(m, a, s)].mean(0) for s in ("left", "right"))
                opening = self._opening(d2, a)
                rows.append([round(opening, 4)] + np.round((np.linalg.inv(T) @ np.append(pc, 1))[:3], 4).tolist())
                drops.append([round(opening, 4), round(float(pc[2] - P.lowest_gripper_point(m, d2, a)), 4)])
                if w == 0.085:
                    ax = (np.linalg.inv(T[:3, :3]) @ (gl - gr))
                    info_arms[a]["closing_axis_tcp"] = np.round(ax / np.linalg.norm(ax), 4).tolist()
            info_arms[a]["pad_centre_vs_opening"] = rows
            info_arms[a]["fingertip_below_pad_centre_m"] = drops

    def _opening(self, d, arm):
        m = self.model
        gl, gr = (P._pad_geoms(m, arm, s) for s in ("left", "right"))
        dist = float(np.linalg.norm(d.geom_xpos[gl].mean(0) - d.geom_xpos[gr].mean(0)))
        th = float(np.min(m.geom_size[gl[0]]) + np.min(m.geom_size[gr[0]]))
        return max(dist - th, 0.0)

    def _capture(self):
        m, d = self.model, self.data
        if self.cam is None:
            return
        self.cam.enable_depth_rendering()
        self.cam.update_scene(d, camera="head", scene_option=self.opt_full)
        dep = self.cam.render().copy()
        self.cam.update_scene(d, camera="head", scene_option=self.opt_robot)
        rdep = self.cam.render().copy()
        self.cam.disable_depth_rendering()
        self.cam.update_scene(d, camera="head", scene_option=self.opt_full)
        rgb = self.cam.render().copy()
        if self.cam_noise > 0:
            dep = np.where(dep > 0, dep + self.rng.normal(0, self.cam_noise, dep.shape) + self.rng.normal(0, self.cam_noise / 2), 0.0)
        far = rdep >= 0.99 * self.model.stat.extent * self.model.vis.map.zfar
        rdep = np.where(far, 0.0, rdep)
        self.frames.append({"t_capture": d.time - self.t0, "arrive": d.time + self.cam_latency,
                            "depth": dep.astype(np.float32), "rgb": rgb, "robot_depth": rdep.astype(np.float32)})

    def _obs(self):
        d = self.data
        while self.frames and self.frames[0]["arrive"] <= d.time + 1e-9:
            f = self.frames.pop(0)
            self.latest = {k: v for k, v in f.items() if k != "arrive"}
        arms = {}
        for a in ("left", "right"):
            q, dq = d.qpos[self.ids[a][0]].copy(), d.qvel[self.ids[a][1]].copy()
            opening = self._opening(d, a)
            contacts = self._pad_contacts(a)
            arms[a] = {"q": q, "dq": dq, "tcp": self._tcp_meas(a), "gripper_opening_m": opening,
                       "gripper_moving": bool(abs(opening - self._last_open.get(a, opening)) > 2e-4) if hasattr(self, "_last_open") else False,
                       "object_detected": bool(contacts >= 2 and self.grip.goal[a] < opening * 1e3 - 1.0)}
        self._last_open = {a: arms[a]["gripper_opening_m"] for a in arms}
        return {"t": d.time - self.t0, "head": self.latest, "arms": arms}

    def _pad_contacts(self, arm):
        d, m = self.data, self.model
        sides = set()
        for k in range(d.ncon):
            c = d.contact[k]
            if c.dist > 0:
                continue
            for g, o in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if g in self.pads[arm] and m.geom_bodyid[o] != m.geom_bodyid[g] and self.arm_body[m.geom_bodyid[o]] != arm:
                    sides.add("l" if "left_pad" in m.body(m.geom_bodyid[g]).name else "r")
        return len(sides)

    def _apply(self, action):
        m, d = self.model, self.data
        for a in ("left", "right"):
            act = action.get(a) or {}
            if "tcp" in act:
                T = np.asarray(act["tcp"], float)
                prev = self.cmd[a]["tcp"] if self.cmd[a]["mode"] == "osc" else self._tcp_meas(a)
                if self.cmd[a]["mode"] != "osc":
                    self.osc[a].start()
                T_c, clipped = _clip_pose(prev, T, LIMITS["tcp_speed_m_s"] * DT, LIMITS["tcp_rot_speed_rad_s"] * DT)
                self.log["clipped_steps"] += int(clipped)
                self.cmd[a] = {"mode": "osc", "tcp": T_c, "q": None}
                T_flange = T_c @ np.linalg.inv(self.T_FT[a])
                self.osc[a].set_target(np.linalg.inv(self._base(a)) @ T_flange)
            elif "q" in act:
                q_goal = np.clip(np.asarray(act["q"], float), self.q_lim[a][:, 0], self.q_lim[a][:, 1])
                self.cmd[a] = {"mode": "joint", "tcp": None, "q": q_goal}
            if "gripper" in act:
                g = act["gripper"]
                self.grip.command(a, None if g == "close" else "open" if g == "open" else float(g) * 1e3)
                self.log["events"].append({"t": round(d.time - self.t0, 3), "arm": a, "gripper": g})
        if "debug_points" in action:
            self.debug_points = [np.asarray(p, float) for p in action["debug_points"]][:20]

    def step(self, action):
        m, d = self.model, self.data
        if self.log["abort"]:
            return self._obs(), True
        self._apply(action or {})
        for a in ("left", "right"):  # joint moves: one 50 ms ramp segment per step at the joint speed limit
            if self.cmd[a]["mode"] == "joint":
                q = d.qpos[self.ids[a][0]].copy()
                step = np.clip(self.cmd[a]["q"] - q, -LIMITS["joint_speed_rad_s"] * DT, LIMITS["joint_speed_rad_s"] * DT)
                self.osc[a].set_joint_target(q + step)
        for _ in range(int(round(DT / m.opt.timestep))):
            self.grip.apply()
            for a in ("left", "right"):
                self.osc[a].pre_step()
            mujoco.mj_step(m, d)
            if d.time + 1e-9 >= self.next_cap:
                self.next_cap += 1.0 / CAM_FPS
                self._capture()
            if self.rec:
                n0 = len(self.rec.frames)
                self.rec.maybe(f"t {d.time - self.t0:5.2f}")
                if len(self.rec.frames) > n0:
                    self._annotate()
        self._record()
        self._safety()
        done = bool(action and action.get("done")) or (d.time - self.t0) > T_MAX or bool(self.log["abort"])
        return self._obs(), done

    def _record(self):
        d = self.data
        v = float(np.linalg.norm(d.cvel[self.bid][3:]))
        pads = {a: self._pad_contacts(a) for a in ("left", "right")}
        self.log["ball"].append({"t": round(d.time - self.t0, 3), "p": d.xpos[self.bid].round(4).tolist(),
                                 "v": round(v, 4), "pads_left": pads["left"], "pads_right": pads["right"],
                                 "pc": {a: d.geom_xpos[self.pads[a]].mean(0).round(4).tolist() for a in ("left", "right")}})

    def _safety(self):
        m, d = self.model, self.data
        if self.log["abort"]:
            return
        for k in range(d.ncon):
            c = d.contact[k]
            if c.dist > 0:
                continue
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            a1, a2 = self.arm_body[b1], self.arm_body[b2]
            if a1 and a2 and a1 != a2:
                self.log["abort"] = f"arms touch: {m.body(b1).name} - {m.body(b2).name}"
            elif (a1 and b2 in self.mount) or (a2 and b1 in self.mount):
                self.log["abort"] = f"arm touches the mount: {m.body(b1).name} - {m.body(b2).name}"
            elif ((a1 and b2 == self.desk_body) or (a2 and b1 == self.desk_body)) and -c.dist * 1e3 > DESK_PRESS_MM:
                self.log["abort"] = f"pressing into the desk ({-c.dist * 1e3:.1f} mm): {m.body(b1).name} - {m.body(b2).name}"
        ql, qr = d.qpos[self.ids["left"][0]], d.qpos[self.ids["right"][0]]
        c = self.clearance_q(ql, qr)
        if c < LIMITS["min_arm_clearance_m"] and not self.log["abort"]:
            self.log["abort"] = f"arm clearance {c * 100:.1f} cm"
        for a in ("left", "right"):
            q = d.qpos[self.ids[a][0]]
            margin = float(np.min(np.minimum(q - self.q_lim[a][:, 0], self.q_lim[a][:, 1] - q)))
            if margin < LIMITS["joint_margin_rad"] and not self.log["abort"]:
                self.log["abort"] = f"{a} joint within {margin:.3f} rad of its limit"
        self.log.setdefault("min_clearance_m", 9.0)
        self.log["min_clearance_m"] = min(self.log["min_clearance_m"], c)

    def _annotate(self):
        import cv2
        f = self.rec.frames[-1]
        T_wc = np.asarray(self.info["head"]["T_world_cam"])
        for p in self.debug_points:
            pc = np.linalg.inv(T_wc) @ np.append(p, 1.0)
            if pc[2] > 0:
                uv = self.K_rec @ (pc[:3] / pc[2])
                cv2.circle(f, (int(uv[0]), int(uv[1])), 6, (255, 220, 0), 2)

    def hold(self, seconds):
        for _ in range(int(round(seconds / DT))):
            self.step({})


def _clip_pose(T_prev, T, max_dp, max_dr):
    T = np.asarray(T, float).copy()
    clipped = False
    dp = T[:3, 3] - T_prev[:3, 3]
    n = float(np.linalg.norm(dp))
    if n > max_dp:
        T[:3, 3] = T_prev[:3, 3] + dp * (max_dp / n)
        clipped = True
    Rr = T[:3, :3] @ T_prev[:3, :3].T
    ang = float(np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1)))
    if ang > max_dr:
        w = np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]]) / (2 * np.sin(ang))
        th = max_dr
        K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        T[:3, :3] = (np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K) @ T_prev[:3, :3]
        clipped = True
    return T, clipped


# ---------------------------------------------------------------- graders
def grade_nudge_catch(env: DuoPolicyEnv) -> dict:
    """Right arm nudges the ball toward +y (left); the left arm catches and picks it up.
    success: at the end the ball is >= 5 cm above where it rests on the desk, held by the left gripper (both
    pads touching), and was never touched by the left arm before the right arm pushed it.
    grasped_while_rolling: when both left pads first touch the ball, it is moving > 3 cm/s (the one-motion
    catch); also reported: the ball's speed then, and whether the left arm stopped the ball before grasping."""
    B = env.log["ball"]
    if not B:
        return {"success": False, "abort": env.log["abort"], "note": "no steps ran"}
    z0 = B[0]["p"][2]
    y0 = B[0]["p"][1]
    t_right = next((b["t"] for b in B if b["pads_right"] >= 1 or abs(b["p"][1] - y0) > 0.01), None)
    first_left = next((b for b in B if b["pads_left"] >= 1), None)
    grasp = next((b for b in B if b["pads_left"] >= 2), None)
    end = B[-1]
    moved = float(B[-1]["p"][1] - y0)
    pushed_left = any(b["p"][1] - y0 > 0.02 for b in B)
    res = {"success": bool(end["pads_left"] >= 2 and end["p"][2] - z0 > 0.05 and not env.log["abort"]),
           "ball_lift_mm": round((end["p"][2] - z0) * 1e3, 1), "ball_pushed_toward_+y": bool(pushed_left),
           "ball_y_travel_mm_at_end": round(moved * 1e3, 1),
           "left_touched_before_push": bool(first_left is not None and (t_right is None or first_left["t"] < t_right)),
           "first_left_touch": first_left and {"t": first_left["t"], "ball_speed_m_s": first_left["v"]},
           "grasp": grasp and {"t": grasp["t"], "ball_speed_m_s": grasp["v"]},
           "grasped_while_rolling": bool(grasp is not None and grasp["v"] > 0.03),
           "abort": env.log["abort"], "min_arm_clearance_m": round(env.log.get("min_clearance_m", 9.0), 4),
           "clipped_command_steps": env.log["clipped_steps"],
           "policy_act_ms_p50_p99": [round(float(np.percentile(env.log["act_ms"], q)), 1) for q in (50, 99)] if env.log["act_ms"] else None,
           "episode_s": round(B[-1]["t"], 2)}
    res["success"] = res["success"] and not res["left_touched_before_push"] and pushed_left
    return res


TASKS = {"nudge_catch": grade_nudge_catch}


def run_episode(policy_path, props, inputs, task="nudge_catch", ball="baseball", params=None, seed=0, cam_noise=0.004,
                cam_latency=0.07, video=None, trace=False):
    spec = importlib.util.spec_from_file_location("policy_mod", policy_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    env = DuoPolicyEnv(props, inputs, ball=ball, params=params, seed=seed, cam_noise=cam_noise,
                       cam_latency=cam_latency, video=video)
    obs = env.reset()
    pol = mod.Policy(env.info)
    error = None
    done = False
    while not done:
        try:
            t = time.perf_counter()
            action = pol.act(obs)
            env.log["act_ms"].append((time.perf_counter() - t) * 1e3)
        except Exception as ex:  # a policy crash ends the episode as a failure
            import traceback
            error = traceback.format_exc(limit=4)
            break
        obs, done = env.step(action)
    if not env.log["abort"] and error is None:
        env.hold(1.0)  # the grader looks 1 s after the policy is done
    res = TASKS[task](env)
    res["policy_error"] = error
    if error:
        res["success"] = False
    res["gripper_events"] = env.log["events"]
    if trace:  # per 50 ms step: ball position / speed, pads touching it, both TCP positions
        res["trace"] = env.log["ball"]
    if env.rec and video and env.rec.frames:
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        env.rec.write(Path(video))
        res["video"] = str(video)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=Path)
    ap.add_argument("props", type=Path)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--task", default="nudge_catch", choices=sorted(TASKS))
    ap.add_argument("--ball", default="baseball")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mu-roll", type=float, default=0.0005, help="ball/desk rolling friction [m]")
    ap.add_argument("--cam-noise", type=float, default=0.004)
    ap.add_argument("--cam-latency", type=float, default=0.07)
    ap.add_argument("--video", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--trace", action="store_true", help="include the per-step ball trace in the result")
    a = ap.parse_args()
    res = run_episode(a.policy, a.props, a.inputs, a.task, a.ball, {"mu_roll": a.mu_roll}, a.seed, a.cam_noise,
                      a.cam_latency, a.video, trace=a.trace)
    txt = json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
