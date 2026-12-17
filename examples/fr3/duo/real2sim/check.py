"""Check a props MJCF against a frozen real observation (capture.py) in the RCS duo scene.

    python check.py props.xml --inputs inputs/<stamp> [--out check_out] [--settle 2.0] [--no-env]

Reports (also <out>/report.json):
  load      compiles in plain MuJoCo and as an RCS gym env (all joints named etc.)
  contents  bodies, free bodies, masses
  contacts  initial interpenetration (> 2 mm) among props and between props and the robots at the real q
  settle    free-body drift after <settle> s of physics with the arms held at q (things should stay put)
  views     per real camera, against the real depth after the per-camera correction of depth_calib.py
            (scale + tilt fitted to the touched desk plane; its residual MAD is the noise floor, ~7 mm):
            depth agreement on props pixels; real surface standing > 8 mm above the desk where the sim has
            nothing standing (missing objects, as blobs); sim objects standing where the real desk is flat.
            "Standing" = above max(8 mm, 3.5 x that camera's noise floor).
            Writes <cam>_sim.png, <cam>_overlay.png, <cam>_depth_err.png (green..red at 25 mm, magenta = no
            sim surface), <cam>_raised.png (magenta = missing in sim, cyan = extra in sim)
  objects   per props object (top-level body), pooled over the cameras: depth error where the sim shows it
            (signed: > 0 = sim surface farther than real, i.e. too low / too small / misplaced)
  summary   the headline numbers
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import depth_calib  # noqa: E402
import scene  # noqa: E402

PEN_TOL = 0.002  # m
DEPTH_RANGE = (0.07, 1.5)  # m, trusted real depth (D405 is good to ~0.5 m, usable beyond)


def is_props(model, body_id: int) -> bool:
    return model.body(body_id).name.startswith(scene.PROPS_ID + "_")


def root_name(model, body_id: int) -> str:
    return model.body(model.body_rootid[body_id]).name


def contents(model) -> dict:
    bodies = [i for i in range(model.nbody) if is_props(model, i)]
    free = [i for i in bodies if model.body_jntnum[i] and model.jnt_type[model.body_jntadr[i]] == mujoco.mjtJoint.mjJNT_FREE]
    geoms = [g for g in range(model.ngeom) if is_props(model, model.geom_bodyid[g])]
    coll = [g for g in geoms if model.geom_contype[g] or model.geom_conaffinity[g]]
    return {"n_bodies": len(bodies), "n_geoms": len(geoms), "n_collision_geoms": len(coll),
            "free_bodies": {model.body(i).name: round(float(model.body_subtreemass[i]), 4) for i in free},
            "n_meshes": int(model.nmesh), "n_textures": int(model.ntex)}


def contacts(model, data) -> list[dict]:
    out = []
    for c in data.contact[: data.ncon]:
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        if not (is_props(model, b1) or is_props(model, b2)) or c.dist > -PEN_TOL:
            continue
        out.append({"a": model.geom(c.geom1).name or model.body(b1).name, "b": model.geom(c.geom2).name or model.body(b2).name,
                    "penetration_mm": round(-c.dist * 1e3, 1),
                    "kind": "props-props" if is_props(model, b1) and is_props(model, b2) else "props-robot"})
    return sorted(out, key=lambda d: -d["penetration_mm"])


def settle(model, data, q, seconds: float) -> dict:
    free = [i for i in range(model.nbody) if is_props(model, i) and model.body_jntnum[i]
            and model.jnt_type[model.body_jntadr[i]] == mujoco.mjtJoint.mjJNT_FREE]
    if not free:
        return {"free_bodies": 0}
    p0 = {i: data.xpos[i].copy() for i in free}
    R0 = {i: data.xmat[i].reshape(3, 3).copy() for i in free}
    data.qvel[:] = 0
    adr = {arm: scene.arm_qpos_adr(model, arm) for arm in q}
    vadr = {arm: np.array([model.jnt_dofadr[model.joint(f"robot{arm}_fr3_joint{k}").id] for k in range(1, 8)]) for arm in q}
    n = int(seconds / model.opt.timestep)
    unstable = False
    for _ in range(n):
        for arm in q:  # the arms are held kinematically at the real q
            data.qpos[adr[arm]] = q[arm]
            data.qvel[vadr[arm]] = 0
        mujoco.mj_step(model, data)
        if not np.all(np.isfinite(data.qpos)):
            unstable = True
            break
    res = {}
    for i in free:
        dp = float(np.linalg.norm(data.xpos[i] - p0[i])) * 1e3
        dR = R0[i].T @ data.xmat[i].reshape(3, 3)
        ang = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
        res[model.body(i).name] = {"moved_mm": round(dp, 1), "rotated_deg": round(ang, 1), "z_end": round(float(data.xpos[i][2]), 3)}
    moved = {k: v for k, v in res.items() if v["moved_mm"] > 5 or v["rotated_deg"] > 5}
    return {"seconds": seconds, "unstable": unstable, "moved": moved, "all": res}


RAISED = 0.008  # m above the desk plane: "something is standing here" (thin paper/tape stays below) ...
RAISED_NOISE = 3.5  # ... at least this many times the camera's desk-depth MAD (low-frequency D405 ripple)
MIN_OBJ_PX = 300  # valid pixels for an object to be scored in a view
MIN_BLOB_PX = 400  # unexplained raised real surface: report connected blobs at least this big


def _heights(depth: np.ndarray, cm: dict, plane: dict) -> np.ndarray:
    """Height above the table plane of the surface seen at every pixel (depth along the optical axis)."""
    x, y = depth_calib.pixel_rays(cm)
    T = np.array(cm["T_world_cam_cv"])
    p = np.stack([x * depth, y * depth, depth], -1) @ T[:3, :3].T + T[:3, 3]
    return (p - np.array(plane["point_world"])) @ np.array(plane["normal_world"])


def _stats(e: np.ndarray) -> dict:
    a = np.abs(e)
    return {"median_abs_mm": round(float(np.median(a)) * 1e3, 1), "median_signed_mm": round(float(np.median(e)) * 1e3, 1),
            "within_10mm": round(float(np.mean(a < 0.01)), 3), "within_25mm": round(float(np.mean(a < 0.025)), 3)}


def render_views(model, data, inputs: Path, meta: dict, out: Path) -> tuple[dict, dict]:
    """Per camera: render, overlay, and score against the (corrected) real depth. Returns (views, per-object
    pixel samples for aggregation across cameras)."""
    import cv2

    rep, samples = {}, {}
    plane = meta.get("table_plane")
    model.light_castshadow[:] = 0  # shadows read as geometry in the overlays
    model.vis.quality.offsamples = 0  # MSAA blends the colour-coded ids of the segmentation render
    obj_of_body = np.array([model.body_rootid[b] if is_props(model, b) else -1 for b in range(model.nbody)])
    # The head camera sits inside its ZED housing on the mount head: hide the housing and the mount when rendering
    # the head view (the real camera does not see them; with the calibrated pose the near plane cuts the housing)
    hide_body = {"head": ("head_zed_mini", "duo_mount_base")}
    HIDDEN_GROUP = 5
    for cam, cm in meta["cameras"].items():
        img_f = cm.get("image")
        if not img_f or not (inputs / img_f).exists():
            continue
        w, h = int(cm["width"]), int(cm["height"])
        real = np.asarray(Image.open(inputs / img_f).convert("RGB"))
        opt = mujoco.MjvOption()
        saved_groups = model.geom_group.copy()
        for name in hide_body.get(cam, ()):
            try:
                root = model.body(name).id
            except KeyError:
                continue
            sub = [b for b in range(model.nbody) if model.body_rootid[b] == model.body_rootid[root] and
                   (b == root or _is_descendant(model, b, root))]
            model.geom_group[np.isin(model.geom_bodyid, sub)] = HIDDEN_GROUP
        opt.geomgroup[HIDDEN_GROUP] = 0
        r = mujoco.Renderer(model, height=h, width=w)
        r.update_scene(data, camera=cam, scene_option=opt)
        sim = r.render()
        r.enable_depth_rendering()
        r.update_scene(data, camera=cam, scene_option=opt)
        sdepth = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(data, camera=cam, scene_option=opt)
        seg = r.render().copy()
        model.geom_group[:] = saved_groups
        r.disable_segmentation_rendering()
        r.close()
        geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        hit = geom >= 0
        body = np.where(hit, model.geom_bodyid[np.maximum(geom, 0)], -1)
        obj = np.where(hit, obj_of_body[np.maximum(body, 0)], -1)  # props root body id, -1 = robot / nothing
        rep[cam] = score_view(cam, cm, inputs, plane, real, sim, sdepth, hit, obj, out, samples)
    return rep, samples


def score_view(cam, cm, inputs, plane, real, sim, sdepth, hit, obj, out, samples):
    """Score one rendered view against the real one (any renderer). sim: HxWx3 uint8, sdepth: depth along the
    optical axis [m], hit: the sim sees a surface, obj: per pixel the props object's id (>= 0), -1 = robot /
    mount / nothing. Adds per-object error samples to `samples` (keyed by the object id)."""
    import cv2
    h, w = sdepth.shape
    if True:
        Image.fromarray(sim).save(out / f"{cam}_sim.png")
        Image.fromarray((0.5 * sim + 0.5 * real).astype(np.uint8)).save(out / f"{cam}_overlay.png")
        robot = hit & (obj < 0)
        props = obj >= 0
        v = {"sim_coverage": {"props": round(float(props.mean()), 3), "robot": round(float(robot.mean()), 3),
                              "none": round(float((~hit).mean()), 3)}}
        depth_f = cm.get("depth")
        if not depth_f or not (inputs / depth_f).exists():
            return v
        rd = depth_calib.apply(depth_calib.load_depth(inputs / depth_f), cm)
        valid = (rd > DEPTH_RANGE[0]) & (rd < DEPTH_RANGE[1])
        corr = cm.get("depth_correction")
        v["depth_corrected"] = bool(corr)
        if corr:
            v["depth_noise_floor_mad_mm"] = corr["plane_residual_after_mm"]["mad"]
        err = sdepth - rd  # > 0: the sim surface is farther than the real one (sim missing / too low)
        m = valid & props
        if m.any():
            v["depth_props"] = {"px": int(m.sum()), **_stats(err[m])}
        v["real_surface_missing_in_sim"] = round(float(np.mean(valid & ~hit) / max(np.mean(valid), 1e-9)), 3)

        # per object: depth agreement where the sim shows it (and it is the front-most surface)
        for o in np.unique(obj[m]):
            mo = m & (obj == o)
            if mo.sum() < MIN_OBJ_PX:
                continue
            samples.setdefault(int(o), {})[cam] = err[mo]

        if plane:
            thr = max(RAISED, RAISED_NOISE * corr["plane_residual_after_mm"]["mad"] * 1e-3) if corr else RAISED
            hr = np.where(valid, _heights(rd, cm, plane), np.nan)
            hs = np.where(hit, _heights(sdepth, cm, plane), np.nan)
            # real surface standing above the desk where the sim has nothing standing (and no robot in front)
            miss = valid & ~robot & (hr > thr) & ~(hs > thr / 2)
            n, lab, st, cen = cv2.connectedComponentsWithStats(miss.astype(np.uint8), connectivity=8)
            blobs = [{"px": int(st[k, cv2.CC_STAT_AREA]), "centre_px": [int(cen[k][0]), int(cen[k][1])],
                      "real_height_mm": round(float(np.nanmedian(hr[lab == k])) * 1e3, 1)}
                     for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= MIN_BLOB_PX]
            raised = valid & ~robot & (hr > thr)
            v["real_raised_unexplained"] = {"threshold_mm": round(thr * 1e3, 1), "fraction_of_raised_px": round(float(miss.sum() / max(raised.sum(), 1)), 3),
                                            "blobs": sorted(blobs, key=lambda b: -b["px"])[:10]}
            # sim standing where the real surface is flat desk: extra / misplaced geometry
            extra = valid & props & (hs > thr) & (hr < thr / 2)
            v["sim_raised_unsupported_px"] = int(extra.sum())
            vis = (0.35 * real).astype(np.uint8)
            vis[miss] = [255, 0, 255]
            vis[extra] = [0, 200, 255]
            Image.fromarray(vis).save(out / f"{cam}_raised.png")

        vis = np.zeros((h, w, 3), np.uint8)
        e = np.where(valid & hit, np.abs(err), np.nan)
        ok = np.isfinite(e)
        t = np.clip(e[ok] / 0.025, 0, 1)[:, None]
        vis[ok] = ((1 - t) * [0, 200, 0] + t * [255, 0, 0]).astype(np.uint8)
        vis[valid & ~hit] = [255, 0, 255]
        Image.fromarray(vis).save(out / f"{cam}_depth_err.png")
        return v


def _is_descendant(model, b: int, root: int) -> bool:
    while b > 0:
        if b == root:
            return True
        b = model.body_parentid[b]
    return False


def per_object(model, samples: dict) -> dict:
    """Depth agreement per props object, pooled over the cameras that see it."""
    objs = {}
    for o, per_cam in samples.items():
        e = np.concatenate(list(per_cam.values()))
        objs[model.body(o).name.removeprefix(scene.PROPS_ID + "_")] = {
            "px": int(e.size), "cameras": sorted(per_cam), **_stats(e),
            # per camera: the wrist D405s misread small objects with no surface texture (cube tops/sides) by 1-3 cm;
            # the head ZED is the most trustworthy view where it sees the object
            "per_camera_median_abs_mm": {c: round(float(np.median(np.abs(x))) * 1e3, 1) for c, x in sorted(per_cam.items())}}
    return dict(sorted(objs.items(), key=lambda kv: -kv[1]["median_abs_mm"]))


def summary(rep: dict) -> dict:
    objs = rep["objects"]
    good = [k for k, v in objs.items() if v["median_abs_mm"] <= 10]
    floors = [v["depth_noise_floor_mad_mm"] for v in rep["views"].values() if "depth_noise_floor_mad_mm" in v]
    unexpl = {c: v["real_raised_unexplained"]["fraction_of_raised_px"] for c, v in rep["views"].items() if "real_raised_unexplained" in v}
    return {"objects_scored": len(objs), "objects_median_abs_le_10mm": len(good),
            "worst_objects": {k: objs[k]["median_abs_mm"] for k in list(objs)[:5]},
            "depth_noise_floor_mad_mm": floors, "real_raised_unexplained": unexpl,
            "interpenetrations": len(rep["contacts"]), "drifting": len(rep["settle"].get("moved", {}))
            if "settle" in rep else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("props", type=Path)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--settle", type=float, default=2.0)
    ap.add_argument("--no-env", action="store_true", help="skip loading as an RCS gym env")
    a = ap.parse_args()
    out = a.out or a.props.resolve().parent / "check_out"
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((a.inputs / "meta.json").read_text())
    q = meta["q"]
    intr = {c: {k: v[k] for k in ("width", "height", "fx", "fy", "cx", "cy")}
            for c, v in meta["cameras"].items() if "fx" in v}
    rep: dict = {"props": str(a.props.resolve()), "inputs": str(a.inputs.resolve())}
    try:
        model, data = scene.build(a.props, q=q, intrinsics=intr, gripper_closure=meta.get("gripper_closure"))
        rep["load"] = {"mujoco": "ok"}
    except Exception as e:  # noqa: BLE001
        rep["load"] = {"mujoco": f"FAILED: {e}"}
        print(json.dumps(rep, indent=1))
        (out / "report.json").write_text(json.dumps(rep, indent=1))
        sys.exit(1)
    if not a.no_env:
        try:
            env = scene.make_env(a.props, headless=True)
            env.reset()
            env.close()
            rep["load"]["rcs_env"] = "ok"
        except Exception as e:  # noqa: BLE001
            rep["load"]["rcs_env"] = f"FAILED: {e}"
    rep["contents"] = contents(model)
    rep["contacts"] = contacts(model, data)
    rep["views"], samples = render_views(model, data, a.inputs, meta, out)
    rep["objects"] = per_object(model, samples)
    rep["settle"] = settle(model, data, q, a.settle)
    rep["summary"] = summary(rep)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("load", "contents", "contacts")}, indent=1))
    print("settle:", json.dumps({k: v for k, v in rep["settle"].items() if k != "all"}))
    for cam, v in rep["views"].items():
        print(f"{cam}:", json.dumps(v))
    print(f"{'object':24s} {'px':>7s} {'|err| mm':>8s} {'signed':>7s} {'<10mm':>6s}  per camera |err| mm")
    for k, v in rep["objects"].items():
        pc = "  ".join(f"{c} {e}" for c, e in v["per_camera_median_abs_mm"].items())
        print(f"{k:24s} {v['px']:7d} {v['median_abs_mm']:8.1f} {v['median_signed_mm']:+7.1f} {v['within_10mm']:6.2f}  {pc}")
    print("summary:", json.dumps(rep["summary"], indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
