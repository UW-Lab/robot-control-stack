"""The code-as-policy harness (policy_env.py) on Isaac Sim: same Policy API, info, obs, actions, aborts and
graders; e2erl's Isaac Lab 3 + Newton duo underneath. Run with the e2erl python:

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=~/e2erl python isaac_policy_env.py <policy.py> runs/<run>/props.xml \\
        --inputs runs/<run>/inputs [--seed 0] [--mu-roll 0.0005] [--video out.mp4] [--out result.json]

What runs where:
  Isaac (physics, 5 ms steps x 2 MJWarp substeps, e2erl's OSC rate): both arms on e2erl's FrankaOSCAction (the
    RCS OSC + fitted joint plant, sysid as policy_env), each given the policy's absolute TCP goal the way RCS's
    set_target does (interpolated from the current pose over 50 ms); the grippers on e2erl's driver PD behind
    the real Robotiq's timing (isaac_gripper.IsaacRobotiqProfile; e2erl's close target, so e2erl's grip); the
    props (MJCF -> USD with the episode's ball variant applied, isaac_check.convert); gravity normal to the desk
    (policy_env's level_desk). The head RGB-D is Isaac's RTX camera with policy_env's K and pose; robot_depth is
    the depth on the robot's own pixels (instance segmentation; MuJoCo renders the robot alone instead, which
    also gives robot depth behind props).
  MuJoCo (policy_env.DuoPolicyEnv without a camera): info, fk / ik / clearance (robot model, as on the real rig)
    and a mirror of the Isaac state every 50 ms step (all robot joints by name, the props' free bodies), on which
    policy_env's own pad-contact, opening, abort and logging code runs, so obs and grading are defined the same.

Joint moves ({arm: {"q": ...}}) raise, as in policy_env (the sysid has no joint controller gains).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
E2ERL = Path.home() / "e2erl"
E2ERL_FROM_RCS = np.array([0.0369, 0.0, 1.1028 - 0.342])  # e2erl world = RCS sim world + this
PHYSICS_DT = 1 / 200  # e2erl RotateEnvOSCCfg: the OSC torque is held over one physics step; 10 ms breaks it
NUM_SUBSTEPS = 2


def props_usd(props: Path, ball: str, params: dict, cache: Path) -> Path:
    """The props with this episode's ball variant, as USD (cached per variant)."""
    from task_scene import variant_xml

    key = hashlib.sha1(json.dumps({"props": props.read_text(), "ball": ball, "params": params},
                                  sort_keys=True).encode()).hexdigest()[:12]
    out = cache / key
    usd = sorted((out / "usd").glob("*.usd*")) if (out / "usd").exists() else []
    if usd:
        return usd[0]
    out.mkdir(parents=True, exist_ok=True)
    xml = props.with_name(f"_isaac_props_{key}_{os.getpid()}.xml")  # next to props: relative asset paths
    xml.write_text(variant_xml(props, ball.removeprefix("props_"), params))
    try:
        # its own process: the converter's pxr is not Kit's
        subprocess.run([sys.executable, str(HERE / "isaac_check.py"), str(xml), "--inputs", str(props.parent),
                        "--out", str(out), "--step", "convert"], check=True, stdout=subprocess.DEVNULL,
                       env=dict(os.environ, MUJOCO_GL="egl"))
    finally:
        xml.unlink(missing_ok=True)
    (out / "variant.json").write_text(json.dumps({"ball": ball, "params": params}))
    return sorted((out / "usd").glob("*.usd*"))[0]


_APP = None


def launch():
    global _APP
    if _APP is None:
        from isaaclab.app import AppLauncher

        _APP = AppLauncher(headless=True, enable_cameras=True, device="cuda:0").app
    return _APP


PAD_TOUCH_TOL_M = 0.0005  # see IsaacDuoPolicyEnv._pad_contacts (a held ball sat 0.05 mm off a mirrored pad)

# video side camera (RCS world): in front of the duo, looking back at both arms and the desk
SIDE_EYE, SIDE_TARGET, SIDE_FOVY, SIDE_WH = (1.85, -0.08, 0.80), (0.42, -0.08, 0.36), 52.0, (1280, 720)


def _look_at(eye, target):
    """OpenCV camera pose (x right, y down, z forward) at eye looking at target, world z up."""
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = eye
    return T


def _quat_wxyz(R):
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(np.asarray(R, float)).as_quat()
    return w, x, y, z


class IsaacDuoPolicyEnv:
    def __init__(self, props, inputs, ball="baseball", params=None, seed=0, cam_noise=0.004, cam_latency=0.07,
                 video: Path | None = None, pads: str = "e2erl", cache: Path | None = None):
        launch()
        import isaaclab.sim as sim_utils
        import torch
        from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import CameraCfg
        from isaaclab.utils import configclass
        from isaaclab_newton.sim.schemas import MujocoCollisionCfg
        from isaaclab_physx.renderers import IsaacRtxRendererCfg
        from pxr import Gf, Sdf, Usd, UsdGeom

        sys.path.insert(0, str(E2ERL))
        from e2erl.envs.isaac.controller.franka_osc import FrankaOSCActionCfg
        from e2erl.envs.isaac.robot.fr3_duo import (FR3_DUO_ARTICULATION, FR3_DUO_ASSET_DIR,
                                                     FR3_DUO_RIG_CALIBRATION, GRIPPER_CLOSE_WIDTH,
                                                     ROBOTIQ_2F85_COMMAND_JOINT_POS_RANGE)
        from e2erl.envs.isaac.scene.fr3_duo import FR3DuoSceneryCfg
        from e2erl.envs.isaac.task.base_env_cfg import BaseEnvCfg

        import policy_env as E

        self.torch = torch
        props, inputs = Path(props).resolve(), Path(inputs).resolve()
        params = dict(params or {})
        self.E = E
        # MuJoCo: info, helpers, mirror for contacts / aborts / logging (no camera, no noise draws)
        self.k = E.DuoPolicyEnv(props, inputs, ball=ball, params=params, seed=seed, cam_noise=0.0,
                                cam_latency=cam_latency, camera=False)
        # Grade pad contact on the mirror with a small tolerance: the mirror poses MuJoCo's pads from Isaac's
        # joint angles, and a ball held in Isaac can sit a fraction of a mm off them (no MuJoCo contact).
        self._mj_pad_contacts = self.k._pad_contacts
        self.k._pad_contacts = self._pad_contacts
        self.pad_gap_log = []
        self.rng = np.random.default_rng(seed)
        self.cam_noise, self.cam_latency = cam_noise, cam_latency
        self.video = video
        self.ball = self.k.ball
        cache = Path(cache) if cache else props.parent / "isaac_policy_cache"
        usd = props_usd(props, ball, params, cache)
        meta = json.loads((inputs / "meta.json").read_text())
        self.meta = meta

        # calibrated right base: USD override layer over e2erl's robot (as isaac_check / grasp_compare)
        work = cache / "robot"
        work.mkdir(parents=True, exist_ok=True)
        src_usd = FR3_DUO_ASSET_DIR / "robot/fr3_duo_robot.usdc"
        rb = FR3_DUO_RIG_CALIBRATION["robot_bases"]["robotright_base"]
        w, x, y, z = rb["quat"]
        ov_path = work / "fr3_duo_robot_calibrated.usda"
        if not ov_path.exists():
            layer = Sdf.Layer.CreateNew(str(ov_path))
            layer.subLayerPaths.append(str(src_usd))
            ov = Usd.Stage.Open(layer)
            base_prim = Usd.Stage.Open(str(src_usd)).GetDefaultPrim()
            ov.SetDefaultPrim(ov.OverridePrim(base_prim.GetPath()))
            geo = base_prim.GetPath().AppendPath("Geometry")
            jp = ov.OverridePrim(geo.AppendPath("robotright_base/PhysicsFixedJoint"))
            jp.CreateAttribute("physics:localPos0", Sdf.ValueTypeNames.Point3f).Set(Gf.Vec3f(*rb["pos"]))
            jp.CreateAttribute("physics:localRot0", Sdf.ValueTypeNames.Quatf).Set(Gf.Quatf(w, x, y, z))
            bp = ov.OverridePrim(geo.AppendPath("robotright_base"))
            M = Gf.Matrix4d().SetRotate(Gf.Quatd(w, x, y, z)) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*rb["pos"]))
            bp.CreateAttribute("xformOp:transform", Sdf.ValueTypeNames.Matrix4d).Set(M)
            bp.CreateAttribute("xformOpOrder", Sdf.ValueTypeNames.TokenArray).Set(["xformOp:transform"])
            layer.Save()
        spawn = FR3_DUO_ARTICULATION.spawn.replace(usd_path=str(ov_path))
        if pads == "ours":  # policy_env's pad contact (task_scene: condim 6, 2 ms)
            spawn = spawn.replace(gripper_pad_collision=MujocoCollisionCfg(solref=(0.002, 1.0), condim=6))

        # head camera: policy_env's K (principal point at the centre, one focal length) and pose
        self.k_info = None
        K = np.array(self.k.K)
        Tc = np.array(E.scene.camera_pose_cv(self.k.model, self.k.data, "head"))
        qw, qx, qy, qz = _quat_wxyz(Tc[:3, :3])
        cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/cam_head", width=E.CAM_W, height=E.CAM_H,
            data_types=["rgb", "distance_to_image_plane", "instance_id_segmentation_fast"],
            renderer_cfg=IsaacRtxRendererCfg(colorize_instance_id_segmentation=False),
            update_period=0, update_latest_camera_pose=True,
            spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(K.reshape(-1).tolist(), E.CAM_W, E.CAM_H,
                                                                   clipping_range=(0.01, 10.0)),
            offset=CameraCfg.OffsetCfg(pos=tuple((Tc[:3, 3] + E2ERL_FROM_RCS).tolist()), rot=(qx, qy, qz, qw),
                                       convention="ros"))
        free = [self.k.model.body(b).name for b in range(self.k.model.nbody)
                if self.k.model.body(b).name.startswith("props_") and self.k.model.body_jntnum[b] > 0
                and self.k.model.jnt_type[self.k.model.body_jntadr[b]] == 0]
        self.free = free

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            robot = FR3_DUO_ARTICULATION.replace(prim_path="{ENV_REGEX_NS}/Robot", spawn=spawn)
            scenery = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scenery",
                                   spawn=FR3DuoSceneryCfg(usd_path=str(FR3_DUO_ASSET_DIR / "scene/fr3_duo_scene.usdc")))
            props = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Props", spawn=sim_utils.UsdFileCfg(usd_path=str(usd)),
                                 init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(E2ERL_FROM_RCS.tolist())))
            light = AssetBaseCfg(prim_path="/World/Light",
                                 spawn=sim_utils.DomeLightCfg(color=(1.0, 1.0, 1.0), intensity=2000.0))
            cam_head = cam

        if video:  # a front / side view for the video only (the policy never sees it)
            Ts = _look_at(np.array(SIDE_EYE), np.array(SIDE_TARGET))
            sw, sh = SIDE_WH
            f = 0.5 * sh / np.tan(np.radians(SIDE_FOVY) / 2)
            sqw, sqx, sqy, sqz = _quat_wxyz(Ts[:3, :3])
            SceneCfg.cam_side = CameraCfg(
                prim_path="{ENV_REGEX_NS}/cam_side", width=sw, height=sh, data_types=["rgb"],
                update_period=0, update_latest_camera_pose=True,
                spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix([f, 0, sw / 2, 0, f, sh / 2, 0, 0, 1], sw, sh,
                                                                       clipping_range=(0.01, 10.0)),
                offset=CameraCfg.OffsetCfg(pos=tuple((Ts[:3, 3] + E2ERL_FROM_RCS).tolist()),
                                           rot=(sqx, sqy, sqz, sqw), convention="ros"))
        for n in free:
            setattr(SceneCfg, n, RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/Props/Geometry/{n.removeprefix('props_')}",
                                                spawn=None))
        sim_cfg = BaseEnvCfg().sim.replace(dt=PHYSICS_DT, render_interval=1)
        sim_cfg.physics.num_substeps = NUM_SUBSTEPS
        n = np.asarray(E.scene.load_table_plane()["normal_world"], float)
        sim_cfg.gravity = tuple((-9.81 * n / np.linalg.norm(n)).tolist())
        self.sim_cfg = sim_cfg
        self.sim = sim_utils.SimulationContext(sim_cfg)
        self.scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=0.0))
        self.sim.reset()
        self.dt = self.sim.get_physics_dt()
        assert abs(self.dt - PHYSICS_DT) < 1e-9, self.dt
        self.robot = self.scene["robot"]
        self.camera = self.scene["cam_head"]
        self.side = self.scene["cam_side"] if video else None
        self.captions = []
        self.dev = self._t(self.robot.data.joint_pos).device
        stage = sim_utils.get_current_stage()
        for nm in ("head_zed_mini", "duo_mount_base"):  # the real head camera sits inside its housing
            p = stage.GetPrimAtPath(f"/World/envs/env_0/Scenery/Geometry/{nm}")
            if p:
                UsdGeom.Imageable(p).MakeInvisible()

        # e2erl's OSC on both arms, driven through a minimal stand-in for its manager env
        self.shim = SimpleNamespace(scene=self.scene, num_envs=1, device=str(self.dev), physics_dt=self.dt,
                                    cfg=SimpleNamespace(sim=sim_cfg, normalize_action_space=False,
                                                        robot=SimpleNamespace(ee_tip_offset=(0.0, 0.0, 0.107))),
                                    _sim_step_counter=0)
        self.osc = {}
        for a in ("left", "right"):
            cfg = FrankaOSCActionCfg(asset_name="robot", joint_names=[f"robot{a}_fr3_joint{i}" for i in range(1, 8)],
                                     sysid_fp=str(E.SYSID), arm=a, scale_xyz_axisangle=(0.0,) * 6)
            self.osc[a] = cfg.class_type(cfg, self.shim)
        self.close_angle = (ROBOTIQ_2F85_COMMAND_JOINT_POS_RANGE[0]
                            + GRIPPER_CLOSE_WIDTH * (ROBOTIQ_2F85_COMMAND_JOINT_POS_RANGE[1]
                                                     - ROBOTIQ_2F85_COMMAND_JOINT_POS_RANGE[0]))

        # mirror maps: Isaac joint index -> MuJoCo qpos / dof address, by name
        m = self.k.model
        names = self.robot.joint_names
        self.jmap = [(i, m.jnt_qposadr[m.joint(nm).id], m.jnt_dofadr[m.joint(nm).id]) for i, nm in enumerate(names)
                     if nm in {m.joint(j).name for j in range(m.njnt)}]
        missing = [nm for nm in names if nm not in {m.joint(j).name for j in range(m.njnt)}]
        assert not missing, f"Isaac joints without a MuJoCo counterpart: {missing}"
        self.arm_jid = {a: [names.index(f"robot{a}_fr3_joint{i}") for i in range(1, 8)] for a in ("left", "right")}
        bn = self.robot.body_names
        self.link0 = {a: bn.index(f"robot{a}_fr3_link0") for a in ("left", "right")}

    # ------------------------------------------------------------ small helpers
    @staticmethod
    def _t(a):
        return a.torch if hasattr(a, "torch") else a

    def _now(self):
        return self.n_phys * self.dt

    def _body_T(self, idx):
        p = self._t(self.robot.data.body_link_pose_w)[0, idx].cpu().numpy().astype(float)
        from scipy.spatial.transform import Rotation

        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(p[3:7]).as_matrix()
        T[:3, 3] = p[:3] - E2ERL_FROM_RCS
        return T

    # ------------------------------------------------------------ mirror
    def _mirror(self):
        k, m = self.k, self.k.model
        d = k.data
        q = self._t(self.robot.data.joint_pos)[0].cpu().numpy()
        dq = self._t(self.robot.data.joint_vel)[0].cpu().numpy()
        for i, qa, va in self.jmap:
            d.qpos[qa], d.qvel[va] = q[i], dq[i]
        from scipy.spatial.transform import Rotation

        for n in self.free:
            o = self.scene[n]
            pose = self._t(o.data.root_link_pose_w)[0].cpu().numpy().astype(float)
            vel = self._t(o.data.root_com_vel_w)[0].cpu().numpy().astype(float)
            j = m.body_jntadr[m.body(n).id]
            qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]
            d.qpos[qa:qa + 3] = pose[:3] - E2ERL_FROM_RCS
            x, y, z, w = pose[3:7]
            d.qpos[qa + 3:qa + 7] = [w, x, y, z]
            R = Rotation.from_quat(pose[3:7]).as_matrix()
            d.qvel[va:va + 3] = vel[:3]
            d.qvel[va + 3:va + 6] = R.T @ vel[3:6]  # MuJoCo free joint: angular velocity in the body frame
        d.time = k.t0 + (self._now() - self.t0)
        import mujoco

        mujoco.mj_forward(m, d)

    # ------------------------------------------------------------ episode
    def reset(self):
        import torch

        from isaac_gripper import IsaacRobotiqProfile

        k = self.k
        k.reset()
        self.info = k.info
        self.T_FT, self.q_lim = k.T_FT, k.q_lim
        self.log = k.log
        robot = self.robot
        names = robot.joint_names
        q = self._t(robot.data.default_joint_pos).clone()
        for a in ("left", "right"):
            q[0, self.arm_jid[a]] = torch.tensor(self.meta["q"][a], dtype=torch.float32, device=self.dev)
        for i, nm in enumerate(names):
            if nm.startswith("gripper"):
                q[0, i] = 0.0  # open, as policy_env
        robot.write_joint_position_to_sim_index(position=q)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        robot.set_joint_position_target_index(target=q)
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.scene.update(dt=0.0)
        for a in ("left", "right"):
            self.osc[a].reset()
        self.grip = {a: IsaacRobotiqProfile(robot, a, self.dt, close_angle=self.close_angle) for a in ("left", "right")}
        self.n_phys = 0
        self.t0 = 0.0
        self._last_open = {}
        # settle 0.5 s holding the start pose (policy_env settles 0.5 s under its OSC too)
        for _ in range(int(round(0.5 / self.dt))):
            self._physics_step()
        self.t0 = self._now()
        self.cmd = {a: {"mode": "osc", "tcp": None} for a in ("left", "right")}
        self._mirror()
        for a in ("left", "right"):
            self.cmd[a]["tcp"] = self._tcp_meas(a)
        self.frames, self.latest, self.debug_points = [], None, []
        self.video_frames = []
        self._capture()
        self.frames[0]["arrive"] = self._now()
        self.next_cap = self._now() + 1.0 / self.E.CAM_FPS
        self.log["backend"] = "isaac"
        return self._obs()

    def _tcp_meas(self, arm):
        return self.k._flange(self.k.data, arm) @ self.T_FT[arm]

    def _physics_step(self):
        torch = self.torch
        self.shim._sim_step_counter += 1
        effort = torch.zeros(1, len(self.robot.joint_names), device=self.dev)
        for term in self.osc.values():
            term.apply_actions()
            effort[:, term.joint_ids] += term.joint_torques
        self.robot.set_joint_effort_target_index(target=effort)
        for g in self.grip.values():
            g.apply()
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.n_phys += 1
        self.scene.update(self.dt)

    def _set_osc_goal(self, arm, T_world_tcp):
        """RCS FrankaOSCArm.set_target: the interpolator runs from the previous goal (the current pose right after
        reset) to the new goal over 1 / policy_rate, as rcs PoseInterp and e2erl's process_actions."""
        import isaaclab.utils.math as math_utils

        torch = self.torch
        term = self.osc[arm]
        T_flange = np.asarray(T_world_tcp, float) @ np.linalg.inv(self.T_FT[arm])
        T_b = np.linalg.inv(self._body_T(self.link0[arm])) @ T_flange
        goal_q = math_utils.quat_from_matrix(torch.tensor(T_b[:3, :3], dtype=torch.float32, device=self.dev)[None])
        flip = (term._goal_quat * goal_q).sum(dim=-1, keepdim=True) < 0
        term._start_pos[:] = term._goal_pos
        term._start_quat[:] = torch.where(flip, -term._goal_quat, term._goal_quat)
        term._goal_pos[:] = torch.tensor(T_b[:3, 3], dtype=torch.float32, device=self.dev)[None]
        term._goal_quat[:] = goal_q
        term._step_counter = self.shim._sim_step_counter

    def _apply(self, action):
        E = self.E
        for a in ("left", "right"):
            act = action.get(a) or {}
            if "tcp" in act:
                T = np.asarray(act["tcp"], float)
                prev = self.cmd[a]["tcp"]
                T_c, clipped = E._clip_pose(prev, T, E.LIMITS["tcp_speed_m_s"] * E.DT,
                                            E.LIMITS["tcp_rot_speed_rad_s"] * E.DT)
                self.log["clipped_steps"] += int(clipped)
                self.cmd[a] = {"mode": "osc", "tcp": T_c}
                self._set_osc_goal(a, T_c)
            elif "q" in act:
                raise ValueError("plant has no joint controller gains")  # as policy_env (rcs FrankaOSCArm)
            if "gripper" in act:
                g = act["gripper"]
                self.grip[a].command(None if g == "close" else "open" if g == "open" else float(g) * 1e3)
                self.log["events"].append({"t": round(self._now() - self.t0, 3), "arm": a, "gripper": g})
        if "debug_points" in action:
            self.debug_points = [np.asarray(p, float) for p in action["debug_points"]][:20]

    def step(self, action):
        E = self.E
        if self.log["abort"]:
            return self._obs(), True
        self._apply(action or {})
        for _ in range(int(round(E.DT / self.dt))):
            self._physics_step()
            if self._now() + 1e-9 >= self.next_cap:
                self.next_cap += 1.0 / E.CAM_FPS
                self._capture()
        self._mirror()
        self.k._record()
        self.k._safety()
        done = bool(action and action.get("done")) or (self._now() - self.t0) > E.T_MAX or bool(self.log["abort"])
        return self._obs(), done

    def hold(self, seconds):
        for _ in range(int(round(seconds / self.E.DT))):
            self.step({})

    # ------------------------------------------------------------ camera / obs
    def _capture(self):
        self.sim.render()
        self.camera.update(dt=0.0, force_recompute=True)
        o = self.camera.data.output
        rgb = o["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
        dep = o["distance_to_image_plane"][0, ..., 0].cpu().numpy().astype(np.float64)
        dep = np.where(np.isfinite(dep) & (dep < 9.9), dep, 0.0)
        inst = o["instance_id_segmentation_fast"][0, ..., 0].cpu().numpy().astype(np.int64)
        info = self.camera.data.info[0] if isinstance(self.camera.data.info, list) else self.camera.data.info
        labels = (info.get("instance_id_segmentation_fast", {}) or {}).get("idToLabels") or {}
        robot_ids = [int(i) for i, p in labels.items() if "/Robot" in str(p)]
        rdep = np.where(np.isin(inst, robot_ids), dep, 0.0)
        if self.cam_noise > 0:
            dep = np.where(dep > 0, dep + self.rng.normal(0, self.cam_noise, dep.shape)
                           + self.rng.normal(0, self.cam_noise / 2), 0.0)
        t = self._now()
        self.frames.append({"t_capture": t - self.t0, "arrive": t + self.cam_latency, "depth": dep.astype(np.float32),
                            "rgb": rgb, "robot_depth": rdep.astype(np.float32)})
        if self.video:
            side = self.side.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
            self.video_frames.append(self._compose(side, self._annotate(rgb, t - self.t0), t - self.t0))

    def _annotate(self, rgb, t):
        import cv2

        f = np.ascontiguousarray(rgb[..., ::-1])
        T_wc = np.asarray(self.info["head"]["T_world_cam"]) if getattr(self, "info", None) else None
        if T_wc is not None:
            K = np.asarray(self.info["head"]["K"])
            for p in self.debug_points:
                pc = np.linalg.inv(T_wc) @ np.append(p, 1.0)
                if pc[2] > 0:
                    uv = K @ (pc[:3] / pc[2])
                    cv2.circle(f, (int(uv[0]), int(uv[1])), 6, (0, 220, 255), 2)
        cv2.putText(f, f"isaac t {t:5.2f}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return f

    def _pad_contacts(self, arm):
        """Pad sides touching something in the mirror, or within PAD_TOUCH_TOL_M of the ball."""
        import mujoco

        k, m, d = self.k, self.k.model, self.k.data
        n = self._mj_pad_contacts(arm)
        near, gaps = set(), {}
        for g in k.pads[arm]:
            side = "l" if "left_pad" in m.body(m.geom_bodyid[g]).name else "r"
            dist = mujoco.mj_geomDistance(m, d, g, k.gid, 0.02, None)
            gaps[side] = min(gaps.get(side, 1.0), dist)
            if dist <= PAD_TOUCH_TOL_M:
                near.add(side)
        t = round(d.time - k.t0, 3)
        if arm == "left" and (not self.pad_gap_log or self.pad_gap_log[-1]["t"] != t):
            self.pad_gap_log.append({"t": t, **{s_: round(v * 1e3, 2) for s_, v in gaps.items()}})
        return max(n, len(near))

    def _compose(self, side_rgb, head_bgr, t):
        """Side view, the head camera (what the policy sees, with its debug points) inset, captions below."""
        import cv2

        f = np.ascontiguousarray(side_rgb[..., ::-1])
        H, W = f.shape[:2]
        ih, iw = H // 3, int(H // 3 * head_bgr.shape[1] / head_bgr.shape[0])
        inset = cv2.resize(head_bgr, (iw, ih), interpolation=cv2.INTER_AREA)
        f[8:8 + ih, W - iw - 8:W - 8] = inset
        cv2.rectangle(f, (W - iw - 9, 7), (W - 8, 8 + ih), (255, 255, 255), 1)
        cv2.putText(f, "head camera (policy input)", (W - iw - 4, ih + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        # live status from the MuJoCo mirror's log (last 50 ms step)
        B = self.log["ball"]
        b = B[-1] if B else None
        status = f"t {t:5.2f} s"
        if b:
            status += f"   ball {b['v'] * 100:4.1f} cm/s   left pads on ball {b['pads_left']}   right {b['pads_right']}"
        (tw, th), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        f[6:6 + th + 14, 6:6 + tw + 14] = (0.35 * f[6:6 + th + 14, 6:6 + tw + 14]).astype(np.uint8)
        cv2.putText(f, status, (13, 13 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        lines = self.captions or []
        bar = np.full((22 * len(lines) + 12, W, 3), 24, np.uint8)
        for i, ln in enumerate(lines):
            cv2.putText(bar, ln, (12, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        return np.vstack([f, bar])

    def _obs(self):
        now = self._now()
        while self.frames and self.frames[0]["arrive"] <= now + 1e-9:
            f = self.frames.pop(0)
            self.latest = {kk: v for kk, v in f.items() if kk != "arrive"}
        k = self.k
        d = k.data
        arms = {}
        for a in ("left", "right"):
            opening = k._opening(d, a)
            contacts = k._pad_contacts(a)
            arms[a] = {"q": d.qpos[k.ids[a][0]].copy(), "dq": d.qvel[k.ids[a][1]].copy(), "tcp": self._tcp_meas(a),
                       "gripper_opening_m": opening,
                       "gripper_moving": bool(abs(opening - self._last_open.get(a, opening)) > 2e-4),
                       "object_detected": bool(contacts >= 2 and self.grip[a].ramp.goal < opening * 1e3 - 1.0)}
        self._last_open = {a: arms[a]["gripper_opening_m"] for a in arms}
        return {"t": now - self.t0, "head": self.latest, "arms": arms}

    def write_video(self, path: Path):
        """H.264 through ffmpeg (raw BGR frames on stdin)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        h, w = self.video_frames[0].shape[:2]
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                              "-s", f"{w}x{h}", "-r", str(self.E.CAM_FPS), "-i", "-", "-c:v", "libx264",
                              "-pix_fmt", "yuv420p", "-crf", "20", str(path)], stdin=subprocess.PIPE)
        for f in self.video_frames:
            p.stdin.write(np.ascontiguousarray(f).tobytes())
        p.stdin.close()
        assert p.wait() == 0, f"ffmpeg failed for {path}"


def run_episode(policy_path, props, inputs, task="nudge_catch", ball="baseball", params=None, seed=0, cam_noise=0.004,
                cam_latency=0.07, video=None, pads="e2erl", trace=False, captions=None):
    import policy_env as E

    spec = importlib.util.spec_from_file_location("policy_mod", policy_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    env = IsaacDuoPolicyEnv(props, inputs, ball=ball, params=params, seed=seed, cam_noise=cam_noise,
                            cam_latency=cam_latency, video=video, pads=pads)
    env.captions = list(captions or [])
    obs = env.reset()
    pol = mod.Policy(env.info)
    error = None
    done = False
    t_wall = time.perf_counter()
    while not done:
        try:
            t = time.perf_counter()
            action = pol.act(obs)
            env.log["act_ms"].append((time.perf_counter() - t) * 1e3)
        except Exception:  # a policy crash ends the episode as a failure
            import traceback
            error = traceback.format_exc(limit=4)
            break
        obs, done = env.step(action)
    if not env.log["abort"] and error is None:
        env.hold(1.0)
    res = E.TASKS[task](env.k)
    res["policy_error"] = error
    if error:
        res["success"] = False
    res["gripper_events"] = env.log["events"]
    if trace:  # per 50 ms step: ball position / speed, pads touching it, both TCP positions
        res["trace"] = env.log["ball"]
        res["pad_gap_mm"] = env.pad_gap_log
    res["backend"] = "isaac"
    res["wall_s"] = round(time.perf_counter() - t_wall, 1)
    if video and env.video_frames:
        env.write_video(Path(video))
        res["video"] = str(video)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=Path)
    ap.add_argument("props", type=Path)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--task", default="nudge_catch")
    ap.add_argument("--ball", default="baseball")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mu-roll", type=float, default=0.0005)
    ap.add_argument("--params", type=json.loads, help="ball / surface variant dict (overrides --mu-roll)")
    ap.add_argument("--cam-noise", type=float, default=0.004)
    ap.add_argument("--cam-latency", type=float, default=0.07)
    ap.add_argument("--pads", choices=["e2erl", "ours"], default="e2erl")
    ap.add_argument("--video", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--trace", action="store_true", help="include the per-step ball trace in the result")
    ap.add_argument("--caption", action="append", help="a caption line under the video (repeatable)")
    a = ap.parse_args()
    launch()
    params = a.params if a.params is not None else {"mu_roll": a.mu_roll}
    res = run_episode(a.policy, a.props, a.inputs, a.task, a.ball, params, a.seed, a.cam_noise, a.cam_latency,
                      a.video, a.pads, trace=a.trace, captions=a.caption)
    txt = json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(txt)
    print("RESULT " + json.dumps({k: res.get(k) for k in ("success", "grasped_while_rolling", "abort", "policy_error",
                                                          "ball_lift_mm", "grasp", "wall_s")}, default=str), flush=True)
    _APP.close()


if __name__ == "__main__":
    main()
