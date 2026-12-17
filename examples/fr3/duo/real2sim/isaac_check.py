"""Check a props MJCF in Isaac Sim (e2erl's FR3 duo: Isaac Lab 3, Newton physics, RTX rendering) against the real
observation, with the same view metrics as check.py (MuJoCo).

    python isaac_check.py props.xml --inputs inputs/<stamp> --out isaac_check_out

runs three steps, each in its own interpreter:
  convert  (e2erl python)       props MJCF -> USD with mujoco_usd_converter (as e2erl's duo assets were made);
                                inline meshes are written out as OBJ first (the converter needs mesh files)
  render   (e2erl python, Isaac) e2erl's duo robot + mount scenery (its own work table and props removed), the
                                props USD in e2erl's frame, the right arm base at its calibrated pose (as RCS), the
                                arms and grippers at the captured q; one world-fixed camera per real camera (meta
                                intrinsics and calibrated pose) rendering RGB, depth and instance ids; also
                                checks the flange poses against RCS's (meta T_world_flange_*)
  score    (rcs python)         check.score_view per camera, per-object depth agreement -> report.json

Frames: e2erl world = RCS duo shared frame + (0.0369, 0, 1.1028) m; RCS sim world = shared + (0, 0, 0.342) m
(matching/export_rig_calibration.py), so e2erl = RCS world + E2ERL_FROM_RCS.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E2ERL = Path.home() / "e2erl"
E2ERL_PY = Path.home() / "miniforge3/envs/e2erl/bin/python"
RCS_PY = Path.home() / "miniforge3/envs/rcs/bin/python"
E2ERL_FROM_RCS = np.array([0.0369, 0.0, 1.1028 - 0.342])
GRIPPER_CLOSED_JOINT = 0.8247423  # e2erl ROBOTIQ_2F85_COMMAND_JOINT_POS_RANGE[0]: driver angle at ctrl 255
FAR = 10.0


# ------------------------------------------------------------------ convert
def convert(props: Path, out: Path) -> Path:
    import xml.etree.ElementTree as ET

    import mujoco
    from mujoco_usd_converter import Converter

    work = out / "usd_src"
    work.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(props)
    root = tree.getroot()
    m = mujoco.MjModel.from_xml_path(str(props))
    # asset paths relative to the props file -> absolute
    for el in root.iter():
        f = el.get("file")
        if f and not Path(f).is_absolute():
            el.set("file", str((props.parent / f).resolve()))
    for el in root.iter("mesh"):
        if el.get("file") is None:
            i = m.mesh(el.get("name")).id
            v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
            fc = m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]]
            p = work / f"inline_{el.get('name')}.obj"
            p.write_text("".join(f"v {a} {b} {c}\n" for a, b, c in v) + "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in fc))
            for k in ("vertex", "face", "normal", "texcoord"):
                el.attrib.pop(k, None)
            # compiled vertices are in the mesh frame already (centred at the mesh's own origin)
            el.set("file", str(p))
            print(f"inline mesh {el.get('name')} -> {p.name} ({len(v)} vertices)")
    # explicit inertials = MuJoCo's compiled ones, so both backends get the same mass properties (the converter's
    # own estimate can violate the triangle inequality, which Newton's MuJoCo solver rejects)
    wb = root.find("worldbody")
    for el in wb.iter("body"):
        n = el.get("name")
        if n is None:
            continue
        b = m.body(n).id
        if m.body_mass[b] <= 0:
            continue
        I = np.array(m.body_inertia[b], float)
        k = int(np.argmax(I))
        others = I.sum() - I[k]
        if I[k] > others * (1 - 1e-3):  # on/over the triangle-inequality limit: float32 rounding fails Newton
            print(f"inertia {n}: {I.tolist()} -> largest axis trimmed to {others * (1 - 1e-3):.6g}")
            I[k] = others * (1 - 1e-3)
        for old in el.findall("inertial"):
            el.remove(old)
        inr = ET.Element("inertial", {
            "pos": " ".join(f"{v:.9g}" for v in m.body_ipos[b]), "quat": " ".join(f"{v:.9g}" for v in m.body_iquat[b]),
            "mass": f"{m.body_mass[b]:.9g}", "diaginertia": " ".join(f"{max(v, 1e-9):.9g}" for v in I)})
        el.insert(0, inr)
    src = work / "props_files.xml"
    tree.write(src)
    Converter().convert(str(src), str(out / "usd"))
    usd = sorted((out / "usd").glob("*.usd*"))[0]
    print("props USD:", usd)
    return usd


def _quat_wxyz(R):
    R = np.asarray(R, float)
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


# ------------------------------------------------------------------ render
def render(props_usd: Path, inputs: Path, out: Path):
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True, device="cuda:0",
                      kit_args=f"--/log/file={out / 'kit.log'}").app  # noqa: F841
    import isaaclab.sim as sim_utils
    import torch
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg
    from isaaclab.utils import configclass
    from isaaclab_physx.renderers import IsaacRtxRendererCfg
    from pxr import Gf, UsdGeom

    sys.path.insert(0, str(E2ERL))
    from e2erl.envs.isaac.robot.fr3_duo import FR3_DUO_ARTICULATION, FR3_DUO_ASSET_DIR, FR3_DUO_RIG_CALIBRATION
    from e2erl.envs.isaac.scene.fr3_duo import FR3DuoSceneryCfg
    from e2erl.envs.isaac.task.base_env_cfg import BaseEnvCfg

    meta = json.loads((inputs / "meta.json").read_text())

    def cam_cfg(name, cm):
        """Omniverse cameras put the principal point at the image centre and use one focal length: render a
        larger image centred on the real principal point, crop it back afterwards (crop[name])."""
        T = np.array(cm["T_world_cam_cv"])
        W, H, cx, cy = int(cm["width"]), int(cm["height"]), float(cm["cx"]), float(cm["cy"])
        pw, ph = int(np.ceil(2 * max(cx, W - cx))), int(np.ceil(2 * max(cy, H - cy)))
        x0, y0 = int(round(pw / 2 - cx)), int(round(ph / 2 - cy))
        crop[name] = (x0, y0, W, H)
        f = 0.5 * (cm["fx"] + cm["fy"])
        K = [f, 0, pw / 2, 0, f, ph / 2, 0, 0, 1]
        qw, qx, qy, qz = _quat_wxyz(T[:3, :3])
        return CameraCfg(
            prim_path=f"{{ENV_REGEX_NS}}/cam_{name}", width=pw, height=ph,
            data_types=["rgb", "distance_to_image_plane", "instance_id_segmentation_fast"],
            renderer_cfg=IsaacRtxRendererCfg(colorize_instance_id_segmentation=False),
            update_period=0, update_latest_camera_pose=True,
            spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(K, pw, ph, clipping_range=(0.01, FAR)),
            offset=CameraCfg.OffsetCfg(pos=tuple((T[:3, 3] + E2ERL_FROM_RCS).tolist()),
                                       rot=(qx, qy, qz, qw), convention="ros"))

    crop = {}

    # right arm base at its calibrated pose (RCS's scene uses the same calibration): an override layer over
    # e2erl's robot USD (the Newton model is built when the scene is created, so edit before that)
    from pxr import Sdf, Usd
    src_usd = FR3_DUO_ASSET_DIR / "robot/fr3_duo_robot.usdc"
    rb = FR3_DUO_RIG_CALIBRATION["robot_bases"]["robotright_base"]
    w, x, y, z = rb["quat"]
    ov_path = out / "fr3_duo_robot_calibrated.usda"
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

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        robot = FR3_DUO_ARTICULATION.replace(prim_path="{ENV_REGEX_NS}/Robot",
                                             spawn=FR3_DUO_ARTICULATION.spawn.replace(usd_path=str(ov_path)))
        scenery = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scenery",
                               spawn=FR3DuoSceneryCfg(usd_path=str(FR3_DUO_ASSET_DIR / "scene/fr3_duo_scene.usdc")))
        props = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Props", spawn=sim_utils.UsdFileCfg(usd_path=str(props_usd)),
                             init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(E2ERL_FROM_RCS.tolist())))
        light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(color=(1.0, 1.0, 1.0), intensity=2000.0))

    cams = {n: cm for n, cm in meta["cameras"].items() if cm.get("image")}
    for n, cm in cams.items():
        setattr(SceneCfg, f"cam_{n}", cam_cfg(n, cm))
    sim_cfg = BaseEnvCfg().sim  # e2erl's Newton / MJWarp settings
    sim = sim_utils.SimulationContext(sim_cfg)
    scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=0.0))
    stage = sim_utils.get_current_stage()
    env = "/World/envs/env_0"
    # the scenery's own floor and walls stand in for the real room behind the masked head pixels; keep them. Its
    # work table and props are deactivated by spawn_fr3_duo_scenery: the props bring their own desk.

    sim.reset()
    robot = scene["robot"]
    names = robot.joint_names
    q = robot.data.default_joint_pos.torch.clone() if hasattr(robot.data.default_joint_pos, "torch") else robot.data.default_joint_pos.clone()
    for arm in ("left", "right"):
        for i, v in enumerate(meta["q"][arm]):
            q[0, names.index(f"robot{arm}_fr3_joint{i + 1}")] = v
        c = float(meta.get("gripper_closure", {}).get(arm, 0.0))
        for k, n in enumerate(names):
            if n.startswith(f"gripper{arm}_"):
                q[0, k] = c * GRIPPER_CLOSED_JOINT
    robot.write_joint_position_to_sim_index(position=q)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
    robot.set_joint_position_target_index(target=q)
    scene.write_data_to_sim()
    sim.forward()
    scene.update(dt=0.0)

    # FK agreement with RCS: flange = link7 * (0, 0, 0.107)
    fk = {}
    bn = robot.body_names
    pose = robot.data.body_link_pose_w.torch if hasattr(robot.data.body_link_pose_w, "torch") else robot.data.body_link_pose_w
    for arm in ("left", "right"):
        p = pose[0, bn.index(f"robot{arm}_fr3_link7")].cpu().numpy()  # pos, quat xyzw
        R = np.array(Gf.Matrix3d(Gf.Rotation(Gf.Quatd(float(p[6]), *map(float, p[3:6])))).GetTranspose())
        flange = p[:3] + R @ [0, 0, 0.107] - E2ERL_FROM_RCS
        Tm = np.array(meta[f"T_world_flange_{arm}"])
        dR = Tm[:3, :3].T @ R
        fk[arm] = {"pos_err_mm": round(float(np.linalg.norm(flange - Tm[:3, 3])) * 1e3, 2),
                   "rot_err_deg": round(float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))), 3)}
    print("flange vs RCS:", fk)

    def grab():
        for _ in range(30):  # RTX accumulates over frames
            sim.render()
        scene.update(dt=0.0)
        res = {}
        for n in cams:
            c = scene[f"cam_{n}"]
            o = c.data.output
            info = c.data.info[0] if isinstance(c.data.info, list) else c.data.info
            seg_info = info.get("instance_id_segmentation_fast", {}) if isinstance(info, dict) else {}
            x0, y0, W, H = crop[n]
            cut = (slice(y0, y0 + H), slice(x0, x0 + W))
            res[n] = {"rgb": o["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)[cut],
                      "depth": o["distance_to_image_plane"][0, ..., 0].cpu().numpy().astype(np.float32)[cut],
                      "inst": o["instance_id_segmentation_fast"][0, ..., 0].cpu().numpy().astype(np.int64)[cut],
                      "id_to_path": {int(k): str(v) for k, v in (seg_info.get("idToLabels") or {}).items()}}
        return res

    # the real head camera sits inside its ZED housing: hide the housing and the mount for the head view only
    hide = [stage.GetPrimAtPath(f"{env}/Scenery/Geometry/{n}") for n in ("head_zed_mini", "duo_mount_base")]
    views = grab()
    for p in hide:
        if p:
            UsdGeom.Imageable(p).MakeInvisible()
    if "head" in cams:
        views["head"] = grab()["head"]
    np.savez_compressed(out / "isaac_views.npz", **{f"{n}__{k}": v for n, d in views.items() for k, v in d.items()
                                                    if k != "id_to_path"})
    (out / "isaac_views.json").write_text(json.dumps({"id_to_path": {n: d["id_to_path"] for n, d in views.items()},
                                                      "flange_vs_rcs": fk}, indent=1))
    print("rendered", {n: d["depth"].shape for n, d in views.items()})
    app.close()


# ------------------------------------------------------------------ score
def score(inputs: Path, out: Path) -> dict:
    sys.path.insert(0, str(HERE))
    from PIL import Image

    import check

    meta = json.loads((inputs / "meta.json").read_text())
    z = np.load(out / "isaac_views.npz")
    side = json.loads((out / "isaac_views.json").read_text())
    rep, samples, names = {}, {}, {}
    for cam, cm in meta["cameras"].items():
        if f"{cam}__depth" not in z:
            continue
        d, inst, rgb = z[f"{cam}__depth"], z[f"{cam}__inst"], z[f"{cam}__rgb"]
        hit = np.isfinite(d) & (d > 0) & (d < FAR * 0.99)
        obj = np.full(d.shape, -1, np.int64)
        for i, path in side["id_to_path"][cam].items():
            parts = path.split("/Props/", 1)
            if len(parts) < 2:
                continue
            seg = parts[1].split("/")
            name = seg[1] if seg[0] in ("Geometry", "geometry") and len(seg) > 1 else seg[0]
            oid = names.setdefault(name, len(names))
            obj[inst == int(i)] = oid
        obj[~hit] = -1
        real = np.asarray(Image.open(inputs / cm["image"]).convert("RGB"))
        rep[cam] = check.score_view(cam, cm, inputs, meta.get("table_plane"), real, rgb, np.where(hit, d, 0.0),
                                    hit, obj, out, samples)
    inv = {v: k for k, v in names.items()}
    objects = {}
    for o, per_cam in samples.items():
        e = np.concatenate(list(per_cam.values()))
        objects[inv[o]] = {"px": int(e.size), "cameras": sorted(per_cam), **check._stats(e),
                           "per_camera_median_abs_mm": {c: round(float(np.median(np.abs(x))) * 1e3, 1)
                                                        for c, x in sorted(per_cam.items())}}
    report = {"backend": "isaac (e2erl FR3 duo, Isaac Lab 3, Newton, RTX)", "flange_vs_rcs": side["flange_vs_rcs"],
              "views": rep, "objects": dict(sorted(objects.items(), key=lambda kv: -kv[1]["median_abs_mm"]))}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("props", type=Path)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("isaac_check_out"))
    ap.add_argument("--step", choices=["all", "convert", "render", "score"], default="all")
    ap.add_argument("--props-usd", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    props, inputs, out = a.props.resolve(), a.inputs.resolve(), a.out.resolve()
    me = str(Path(__file__).resolve())
    if a.step == "convert":
        convert(props, out)
    elif a.step == "render":
        render(a.props_usd or sorted((out / "usd").glob("*.usd*"))[0], inputs, out)
    elif a.step == "score":
        r = score(inputs, out)
        print(json.dumps({"flange_vs_rcs": r["flange_vs_rcs"], "objects": {k: v["median_abs_mm"] for k, v in r["objects"].items()},
                          "views": {c: {k: v.get(k) for k in ("depth_props", "real_surface_missing_in_sim")} for c, v in r["views"].items()}}, indent=1))
    else:
        env = dict(os.environ, PYTHONPATH=str(E2ERL), OMNI_KIT_ACCEPT_EULA="YES")  # as e2erl's own Isaac runs
        for step, py in (("convert", E2ERL_PY), ("render", E2ERL_PY), ("score", RCS_PY)):
            print(f"== {step}", flush=True)
            subprocess.run([str(py), me, str(props), "--inputs", str(inputs), "--out", str(out), "--step", step],
                           check=True, env=env if step != "score" else dict(os.environ, MUJOCO_GL="egl"))


if __name__ == "__main__":
    main()
