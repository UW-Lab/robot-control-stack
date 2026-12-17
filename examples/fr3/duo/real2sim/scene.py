"""The real2sim scene: RCS's calibrated duo (robots, mount, cameras) + a props MJCF.

The robot side is fixed and comes from RCS: EmptyWorldFR3DuoMatched (matched joint dynamics, ZED Mini
head camera, D405 wrist cameras on the Robotiq mounts) with the calibrated arm bases of duo_config.
Everything else in the scene (desk, props, objects) is the props MJCF: the file an agent writes. It is
attached through RCS's own SimEnvCreatorConfig.world_frame_objects, so the same file loads in an RCS
gym env (make_env) and in plain MuJoCo (build).

Props MJCF contract (see TASK.md): top-level bodies under <worldbody> (fixed ones without joints, movable
ones with a named <freejoint name=".."/>: RCS needs every joint named), no geoms directly in <worldbody>, poses in the RCS duo world frame (metres,
Z up). Every name gets the prefix "props_". The RCS floor plane (z=0) is removed when props are given: the props
must bring their own support surfaces.

    python scene.py [props.xml]          # open the composed scene in the MuJoCo viewer
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
DUO = HERE.parent
sys.path.insert(0, str(DUO))
sys.path.insert(0, str(DUO / "matching"))

import rcs  # noqa: E402
from duo_config import apply_calibrated_mount  # noqa: E402
from sim_gripper import GRIP_FORCE_N, apply_gripper_force  # noqa: E402
from rcs.envs.configs import EmptyWorldFR3DuoMatched  # noqa: E402

ARMS = ("left", "right")
CAMERAS = ("head", "left_wrist", "right_wrist")
FLANGE_Z = 0.107  # link7 -> flange (libfranka F)
PROPS_ID = "props"  # RCS object id; every name in the props MJCF gets the prefix "props_"
CALIB_CAM = DUO / "matching" / "reports" / "calib_cam.json"
CALIB_TABLE = DUO / "matching" / "reports" / "calib.json"
# MuJoCo cameras look along -z with y up; OpenCV along +z with y down
CV_FLIP = np.diag([1.0, -1.0, -1.0])


def duo_config(props: str | Path | None = None):
    creator = EmptyWorldFR3DuoMatched()
    cfg = apply_calibrated_mount(creator.config())
    if props is not None:
        cfg.world_frame_objects = {PROPS_ID: (str(Path(props).resolve()), rcs.common.Pose())}
    return creator, cfg


def _principal_selftest():
    """The principal-point sign convention _set_intrinsics relies on (a sphere on the optical axis must land on
    the OpenCV principal point). Run once per process; raises if MuJoCo's convention changes."""
    global _PRINCIPAL_OK
    if globals().get("_PRINCIPAL_OK"):
        return
    import numpy as np
    xml = """<mujoco><worldbody><camera name="c" pos="0 0 0" xyaxes="1 0 0 0 1 0" sensorsize="0.16 0.12"
      resolution="160 120" focalpixel="200 200" principalpixel="{px} {py}"/><geom type="sphere" size="0.02"
      pos="0 0 -1" rgba="1 0 0 1"/></worldbody></mujoco>"""
    cx, cy = 89.5, 49.5  # OpenCV principal point to reproduce
    m = mujoco.MjModel.from_xml_string(xml.format(px=79.5 - cx, py=59.5 - cy))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    with mujoco.Renderer(m, 120, 160) as r:
        r.update_scene(d, camera="c")
        v, u = np.nonzero(r.render()[..., 0] > 128)
    if abs(u.mean() - cx) > 0.6 or abs(v.mean() - cy) > 0.6:
        raise RuntimeError(f"MuJoCo principal-point convention changed: sphere at ({u.mean():.1f}, {v.mean():.1f}), "
                           f"expected ({cx}, {cy}); fix scene._set_intrinsics")
    _PRINCIPAL_OK = True


def _set_intrinsics(spec: mujoco.MjSpec, intrinsics: dict[str, dict]):
    """Real pinhole intrinsics (pixels, undistorted image) on the MuJoCo cameras."""
    _principal_selftest()
    for cam in spec.cameras:
        k = intrinsics.get(cam.name)
        if k is None:
            continue
        w, h = int(k["width"]), int(k["height"])
        cam.resolution = [w, h]
        cam.sensor_size = [w * 1e-3, h * 1e-3]  # 1 px = 1 mm: focal/principal in px map 1:1
        cam.focal_pixel = [k["fx"], k["fy"]]
        # MuJoCo's principal point is an offset from the sensor centre that moves the image centre to
        # (W-1)/2 - px, (H-1)/2 - py (measured on MuJoCo 4.0.1, both axes; see _principal_selftest)
        cam.principal_pixel = [(w - 1) / 2 - k["cx"], (h - 1) / 2 - k["cy"]]


def compose(props: str | Path | None = None, keep_floor: bool | None = None,
            intrinsics: dict[str, dict] | None = None):
    """The RCS ModelComposer of the scene (call .get_model() to compile)."""
    creator, cfg = duo_config(props)
    composer = creator.create_model(cfg)
    spec = composer.spec
    if keep_floor is None:
        keep_floor = props is None
    if not keep_floor:
        floor = next((g for g in spec.worldbody.geoms if g.name == "floor"), None)
        if floor is not None:
            spec.delete(floor)
    if intrinsics:
        _set_intrinsics(spec, intrinsics)
    spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, 1920)
    spec.visual.global_.offheight = max(spec.visual.global_.offheight, 1080)
    return composer


def load_wrist_calibration() -> dict[str, np.ndarray]:
    """Hand-eye T_flange_cam (OpenCV camera frame) per arm from matching/calib_cam.py."""
    if not CALIB_CAM.exists():
        return {}
    rep = json.loads(CALIB_CAM.read_text())
    out = {}
    for arm in ARMS:
        r = rep.get(f"wrist_{arm}")
        if r:
            out[arm] = np.array(r["methods"][r["best"]]["T_flange_cam"])
    return out


def load_table_plane() -> dict | None:
    if not CALIB_TABLE.exists():
        return None
    rep = json.loads(CALIB_TABLE.read_text())
    t = {k: v for k, v in rep.items() if k.startswith("table_from_")}
    if not t:
        return None
    p = np.mean([v["point_world"] for v in t.values()], axis=0)
    n = np.mean([v["normal_world"] for v in t.values()], axis=0)
    return {"point_world": p.tolist(), "normal_world": (n / np.linalg.norm(n)).tolist(),
            "source": "fingertip touches, matching/calib.py", "per_arm": t}


def arm_qpos_adr(model: mujoco.MjModel, arm: str) -> np.ndarray:
    return np.array([model.jnt_qposadr[model.joint(f"robot{arm}_fr3_joint{i}").id] for i in range(1, 8)])


def set_arms(model: mujoco.MjModel, data: mujoco.MjData, q: dict[str, list[float]]):
    for arm, qa in q.items():
        data.qpos[arm_qpos_adr(model, arm)] = qa
        acts = [model.actuator(f"robot{arm}_fr3_joint{i}").id for i in range(1, 8)]
        data.ctrl[acts] = qa


def set_grippers(model: mujoco.MjModel, data: mujoco.MjData, closure: dict[str, float], seconds: float = 1.0):
    """Robotiq closure 0 (open) .. 1 (closed, nothing grasped): servo the tendon actuator for <seconds>
    while every non-gripper joint is held where it is, so the linkage stays consistent."""
    if not closure:
        return
    grip = np.zeros(model.njnt, bool)
    for j in range(model.njnt):
        grip[j] = model.joint(j).name.startswith("gripper")
    hold_q = np.concatenate([np.arange(model.jnt_qposadr[j], model.jnt_qposadr[j] + _nq(model, j)) for j in range(model.njnt) if not grip[j]] or [np.zeros(0, int)])
    hold_v = np.concatenate([np.arange(model.jnt_dofadr[j], model.jnt_dofadr[j] + _nv(model, j)) for j in range(model.njnt) if not grip[j]] or [np.zeros(0, int)])
    q0 = data.qpos[hold_q].copy()
    for arm, c in closure.items():
        data.ctrl[model.actuator(f"gripper{arm}_fingers_actuator").id] = 255.0 * float(c)
    for _ in range(int(seconds / model.opt.timestep)):
        data.qpos[hold_q] = q0
        data.qvel[hold_v] = 0
        mujoco.mj_step(model, data)
    data.qpos[hold_q] = q0
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)


def _nq(model, j) -> int:
    return {0: 7, 1: 4}.get(int(model.jnt_type[j]), 1)


def _nv(model, j) -> int:
    return {0: 6, 1: 3}.get(int(model.jnt_type[j]), 1)


def T_of(pos, mat) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(mat).reshape(3, 3), pos
    return T


def flange_pose(model, data, arm) -> np.ndarray:
    l7 = model.body(f"robot{arm}_fr3_link7").id
    return T_of(data.xpos[l7], data.xmat[l7]) @ T_of([0, 0, FLANGE_Z], np.eye(3))


def apply_wrist_calibration(model: mujoco.MjModel, data: mujoco.MjData, calib: dict[str, np.ndarray]):
    """Move the wrist cameras to the hand-eye calibration (camera pose in its parent body is fixed, so
    any q works). Leaves data forwarded."""
    mujoco.mj_forward(model, data)
    for arm, T_fc in calib.items():
        cid = model.camera(f"{arm}_wrist").id
        body = model.cam_bodyid[cid]
        T_wb = T_of(data.xpos[body], data.xmat[body])
        T_wc = flange_pose(model, data, arm) @ T_fc
        T_wc[:3, :3] = T_wc[:3, :3] @ CV_FLIP
        T_bc = np.linalg.inv(T_wb) @ T_wc
        model.cam_pos[cid] = T_bc[:3, 3]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, T_bc[:3, :3].ravel())
        model.cam_quat[cid] = quat
    mujoco.mj_forward(model, data)


HEAD_CALIB = HERE / "head_calib.json"


def load_head_calibration() -> np.ndarray | None:
    """World pose (OpenCV convention) of the ZED Mini left camera from calib_head.py, or None (CAD)."""
    if not HEAD_CALIB.exists():
        return None
    return np.array(json.loads(HEAD_CALIB.read_text())["T_world_head_cv"])


def apply_head_calibration(model: mujoco.MjModel, data: mujoco.MjData, T_wc_cv: np.ndarray | None):
    if T_wc_cv is None:
        return
    mujoco.mj_forward(model, data)
    cid = model.camera("head").id
    body = model.cam_bodyid[cid]
    T_wc = T_wc_cv.copy()
    T_wc[:3, :3] = T_wc[:3, :3] @ CV_FLIP
    T_bc = np.linalg.inv(T_of(data.xpos[body], data.xmat[body])) @ T_wc
    model.cam_pos[cid] = T_bc[:3, 3]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, T_bc[:3, :3].ravel())
    model.cam_quat[cid] = quat
    mujoco.mj_forward(model, data)


def camera_pose_cv(model, data, name: str) -> np.ndarray:
    """World pose of a camera in the OpenCV convention (x right, y down, z forward)."""
    c = model.camera(name).id
    T = T_of(data.cam_xpos[c], data.cam_xmat[c])
    T[:3, :3] = T[:3, :3] @ CV_FLIP
    return T


def build(props: str | Path | None = None, q: dict[str, list[float]] | None = None,
          intrinsics: dict[str, dict] | None = None, wrist_calibration: bool = True,
          keep_floor: bool | None = None, gripper_closure: dict[str, float] | None = None,
          head_calibration: bool = True, grip_force: float | None = GRIP_FORCE_N) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compiled model + data: arms at q (default RCS duo home), grippers at the given closure (0 open .. 1
    closed), wrist cameras (hand-eye) and head camera (calib_head.py) calibrated when available, finger
    actuators capped to the real grip force (per pad, N; None: RCS's uncapped servo).
    make_env() keeps RCS's CAD camera poses."""
    composer = compose(props, keep_floor=keep_floor, intrinsics=intrinsics)
    model = composer.get_model()
    if grip_force is not None:
        apply_gripper_force(model, grip_force)
    data = mujoco.MjData(model)
    if q is None:
        q = {"left": list(rcs.HOME_POSITIONS["FR3_DUO_LEFT"]), "right": list(rcs.HOME_POSITIONS["FR3_DUO_RIGHT"])}
    set_arms(model, data, q)
    set_grippers(model, data, gripper_closure or {})
    if wrist_calibration:
        apply_wrist_calibration(model, data, load_wrist_calibration())
    if head_calibration:
        apply_head_calibration(model, data, load_head_calibration())
    mujoco.mj_forward(model, data)
    return model, data


def make_env(props: str | Path, **overrides):
    """The RCS gym env (joint control, matched dynamics) with the props in the scene."""
    creator, cfg = duo_config(props)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    composer = compose(props)  # same scene as build(): floor removed
    return apply_gripper_force(creator.create_env_from_model(cfg, composer))


if __name__ == "__main__":
    import mujoco.viewer

    props = sys.argv[1] if len(sys.argv) > 1 else None
    model, data = build(props)
    mujoco.viewer.launch(model, data)
