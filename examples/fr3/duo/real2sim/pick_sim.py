"""Scripted top-down pick of a props cube in sim, and which physics parameters the outcome depends on.

No robot. Builds the reconstructed scene (scene.build: calibrated duo, arms at the capture's q), then the
chosen arm: IK to 10 cm above the cube with the fingers across two cube faces -> test close in the air to
measure how far the fingertips swing below the open pad centre -> down to the lowest grasp height whose
fingertips clear the desk by 3 mm (centre height for tall objects) ->
Robotiq grasp (ctrl 255; finger force capped to the real 50 N per pad by scene.build) -> lift 10 cm ->
hold 1 s, through the arm's position actuators (min-jerk joint
paths). The other arm holds its pose.

Measured per run:
  success        cube >= 8 cm above its start at the end and between the pads
  push_mm        cube xy displacement while the fingers close (before the lift): what a policy sees as the
                 cube "jumping" at grasp time
  slip_mm        cube motion relative to the pad midpoint from the end of closing to the end of the hold
  tilt_deg       cube rotation in the grasp at the end
  width          normalized finger width at the end (what the gripper observation reports)

The sweep varies one parameter at a time around the props file's values (vision-only guesses from the
agent) to show which ones the pick is sensitive to, i.e. which are worth measuring on the real cube.

    python pick_sim.py runs/<run>/props.xml --inputs runs/<run>/inputs [--cube red_block] [--arm left]
        [--sweep [--only mass_scale ...]] [--video out.mp4]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import scene  # noqa: E402
from sim_gripper import apply_gripper_force  # noqa: E402  (scene.py puts the duo folder on sys.path)

HERE = Path(__file__).resolve().parent
LIFT = 0.10
APPROACH = 0.10


# ----------------------------------------------------------------------------------------------------------
def _arm_ids(model, arm):
    jn = [f"robot{arm}_fr3_joint{i}" for i in range(1, 8)]
    qadr = np.array([model.jnt_qposadr[model.joint(n).id] for n in jn])
    vadr = np.array([model.jnt_dofadr[model.joint(n).id] for n in jn])
    act = np.array([model.actuator(n).id for n in jn])
    return qadr, vadr, act


_PAD_GEOMS: dict = {}


def _pad_geoms(model, arm, side):
    key = (id(model), arm, side)
    if key not in _PAD_GEOMS:
        b = model.body(f"gripper{arm}_{side}_pad").id
        _PAD_GEOMS[key] = [g for g in range(model.ngeom) if model.geom_bodyid[g] == b]
    return _PAD_GEOMS[key]


def tcp(model, data, arm):
    """Pad midpoint (grasp centre, from the pad collision geoms: the pad bodies' origins sit ~11 cm up the
    finger), the link7 orientation and the left->right pad vector."""
    a = data.geom_xpos[_pad_geoms(model, arm, "left")].mean(0)
    b = data.geom_xpos[_pad_geoms(model, arm, "right")].mean(0)
    return 0.5 * (a + b), data.xmat[model.body(f"robot{arm}_fr3_link7").id].reshape(3, 3).copy(), b - a


def ik(model, data, arm, p_goal, R_goal, q0, iters=300):
    """Damped least squares on the pad midpoint + link7 orientation; data is restored afterwards."""
    qadr, vadr, _ = _arm_ids(model, arm)
    save = data.qpos.copy()
    data.qpos[qadr] = q0
    body = model.body(f"robot{arm}_fr3_link7").id
    lo, hi = model.jnt_range[[model.joint(f"robot{arm}_fr3_joint{i}").id for i in range(1, 8)]].T
    for _ in range(iters):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        p, R, _ = tcp(model, data, arm)
        e_p = p_goal - p
        e_r = 0.5 * sum(np.cross(R[:, i], R_goal[:, i]) for i in range(3))
        if np.linalg.norm(e_p) < 1e-5 and np.linalg.norm(e_r) < 1e-4:
            break
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jac(model, data, jp, jr, p, body)
        J = np.vstack([jp[:, vadr], jr[:, vadr]])
        e = np.concatenate([e_p, e_r])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        data.qpos[qadr] = np.clip(data.qpos[qadr] + dq, lo + 1e-3, hi - 1e-3)
    q = data.qpos[qadr].copy()
    err = float(np.linalg.norm(e_p))
    data.qpos[:] = save
    mujoco.mj_forward(model, data)
    return q, err


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def grasp_orientation(R_now, finger_dir, cube_R):
    """Hand pointing straight down (link7 z = -world z) with the closing direction along the cube side-face
    normal closest to the current one."""
    a = np.array([0.0, 0.0, 1.0])  # link7 z (approach) in its own frame
    b = R_now.T @ finger_dir
    b = b - (b @ a) * a
    b /= np.linalg.norm(b)
    f = finger_dir[:2] / np.linalg.norm(finger_dir[:2])
    normals = [cube_R[:, k] * sgn for k in (0, 1) for sgn in (1, -1)]
    n = max(normals, key=lambda v: (v[:2] / np.linalg.norm(v[:2])) @ f)
    n = np.array([n[0], n[1], 0.0]) / np.linalg.norm(n[:2])
    A = np.array([0.0, 0.0, -1.0])
    L = np.column_stack([a, b, np.cross(a, b)])
    W = np.column_stack([A, n, np.cross(A, n)])
    return W @ L.T


def _under(model, b, root):
    while b > 0:
        if b == root:
            return True
        b = model.body_parentid[b]
    return False


FINGER_CLEARANCE = 0.003


def lowest_gripper_point(model, data, arm):
    """Lowest world z of the gripper's collision geoms (bounding boxes) in the current state."""
    low = np.inf
    for g in _gripper_geoms(model, arm):
        c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        R = data.geom_xmat[g].reshape(3, 3)
        low = min(low, data.geom_xpos[g][2] + R[2] @ c - np.abs(R[2]) @ h)
    return float(low)


def _gripper_geoms(model, arm):
    key = (id(model), arm, "all")
    if key not in _PAD_GEOMS:
        _PAD_GEOMS[key] = [g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name.startswith(f"gripper{arm}_")
                           and (model.geom_contype[g] or model.geom_conaffinity[g])]
    return _PAD_GEOMS[key]


def minjerk(q0, q1, T, dt):
    n = max(2, int(T / dt))
    s = np.linspace(0, 1, n)
    s = 10 * s**3 - 15 * s**4 + 6 * s**5
    return q0 + (q1 - q0) * s[:, None]


# ----------------------------------------------------------------------------------------------------------
def run_pick(model, data, arm, cube, offset=(0.0, 0.0), grasp_ctrl=255.0, video=None):
    qadr, vadr, act = _arm_ids(model, arm)
    other = "right" if arm == "left" else "left"
    oq, _, oact = _arm_ids(model, other)
    dt = model.opt.timestep
    cid = model.body(cube).id
    gact = model.actuator(f"gripper{arm}_fingers_actuator").id
    data.ctrl[oact] = data.qpos[oq]
    data.ctrl[act] = data.qpos[qadr]
    data.ctrl[gact] = 0.0
    frames, renderer = [], None
    opt = mujoco.MjvOption()
    if video:
        renderer = mujoco.Renderer(model, 480, 640)
        for name in ("head_zed_mini", "duo_mount_base"):  # the head camera sits inside these (see check.py)
            r = model.body_rootid[model.body(name).id]
            sub = [b for b in range(model.nbody) if model.body_rootid[b] == r and _under(model, b, model.body(name).id)]
            model.geom_group[np.isin(model.geom_bodyid, sub)] = 5
        opt.geomgroup[5] = 0
    log = {"t": [], "cube": [], "tcp": []}

    def step(n, ctrl_path=None):
        for i in range(n):
            if ctrl_path is not None:
                data.ctrl[act] = ctrl_path[min(i, len(ctrl_path) - 1)]
            mujoco.mj_step(model, data)
            if i % 20 == 0:
                p, _, _ = tcp(model, data, arm)
                log["t"].append(data.time)
                log["cube"].append(data.xpos[cid].copy())
                log["tcp"].append(p)
                if renderer is not None and i % 40 == 0:
                    renderer.update_scene(data, camera="head", scene_option=opt)
                    frames.append(renderer.render().copy())

    step(int(0.5 / dt))  # open + settle
    c0 = data.xpos[cid].copy()
    half = float(model.geom_size[model.body_geomadr[cid]][2])
    p_now, R_now, fdir = tcp(model, data, arm)
    R_goal = grasp_orientation(R_now, fdir, data.xmat[cid].reshape(3, 3))
    target = c0 + np.array([offset[0], offset[1], 0.0])
    q_now = data.qpos[qadr].copy()
    q_pre, e1 = q_now, 1.0
    for _ in range(5):  # restarts from a slightly perturbed start if DLS stalls
        q_pre, e1 = ik(model, data, arm, target + [0, 0, APPROACH], R_goal, q_pre, iters=600)
        if e1 < 1e-3:
            break
        q_pre = q_now + np.random.default_rng(_).normal(0, 0.2, 7)
    step(int(2.0 / dt), minjerk(q_now, q_pre, 2.0, dt))
    # test close in the air: how far below the pad centre the gripper reaches while the fingers close down to
    # the cube's width (the 2F-85's linkage swings the fingertips down along an arc on the way)
    drop = 0.0
    z_open = tcp(model, data, arm)[0][2]  # pad centre with the fingers open: what the grasp target positions
    data.ctrl[gact] = grasp_ctrl
    t0 = data.time
    while data.time - t0 < 1.5:
        step(int(0.01 / dt))
        p_mid, _, gapv = tcp(model, data, arm)
        drop = max(drop, z_open - lowest_gripper_point(model, data, arm))
        if np.linalg.norm(gapv) < 2 * half:
            break
    data.ctrl[gact] = 0.0
    step(int(1.0 / dt))
    support = c0[2] - half
    target = target + [0.0, 0.0, max(0.0, support + FINGER_CLEARANCE + drop - target[2])]
    q_grasp, e2 = ik(model, data, arm, target, R_goal, q_pre)
    grasp_height_mm = float(target[2] - c0[2]) * 1e3
    q_lift, e3 = ik(model, data, arm, target + [0, 0, LIFT], R_goal, q_grasp)
    step(int(1.5 / dt), minjerk(q_pre, q_grasp, 1.5, dt))
    step(int(0.3 / dt))
    track_mm = float(np.linalg.norm(tcp(model, data, arm)[0] - target)) * 1e3
    if track_mm > 5:
        print(f"  warning: hand {track_mm:.1f} mm from the grasp target (ik {e1*1e3:.1f}/{e2*1e3:.1f} mm)")
    c_before = data.xpos[cid].copy()
    data.ctrl[gact] = grasp_ctrl
    t_close = data.time
    gap_prev = None  # wait until the pad gap stops changing (max 3 s)
    while data.time - t_close < 3.0:
        step(int(0.1 / dt))
        gap = float(np.linalg.norm(tcp(model, data, arm)[2]))
        if gap_prev is not None and abs(gap - gap_prev) < 1e-4 and data.time - t_close > 0.3:
            break
        gap_prev = gap
    close_s = data.time - t_close
    c_closed = data.xpos[cid].copy()
    rel0 = data.xpos[cid] - tcp(model, data, arm)[0]
    R0 = data.xmat[cid].reshape(3, 3).copy()
    step(int(1.5 / dt), minjerk(q_grasp, q_lift, 1.5, dt))
    step(int(1.0 / dt))
    p_end, _, _ = tcp(model, data, arm)
    rel1 = data.xpos[cid] - p_end
    R1 = data.xmat[cid].reshape(3, 3)
    tilt = float(np.degrees(np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1))))
    lifted = float(data.xpos[cid][2] - c0[2])
    between = float(np.linalg.norm(rel1)) < half * 1.5
    # normalized width as RCS reports it is out of scope here; use the pad distance
    width_mm = float(np.linalg.norm(tcp(model, data, arm)[2])) * 1e3
    out = {"success": bool(lifted > 0.08 and between), "lifted_mm": round(lifted * 1e3, 1),
           "push_mm": round(float(np.linalg.norm((c_closed - c_before)[:2])) * 1e3, 2),
           "push_z_mm": round(float(c_closed[2] - c_before[2]) * 1e3, 2),
           "slip_mm": round(float(np.linalg.norm(rel1 - rel0)) * 1e3, 2), "tilt_deg": round(tilt, 2),
           "pad_distance_mm": round(width_mm, 1), "close_s": round(close_s, 2),
           "grasp_above_centre_mm": round(grasp_height_mm, 1), "fingertip_drop_mm": round(drop * 1e3, 1), "track_err_mm": round(track_mm, 1),
           "ik_err_mm": round(max(e1, e2, e3) * 1e3, 2)}
    if renderer is not None:
        import cv2
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
        for f in frames:
            vw.write(f[:, :, ::-1])
        vw.release()
        for k, i in (("start", 0), ("grasp", len(frames) * 5 // 8), ("end", -1)):
            cv2.imwrite(str(Path(video).with_suffix(f".{k}.png")), frames[i][:, :, ::-1])
        out["video"] = str(video)
    return out


# ----------------------------------------------------------------------------------------------------------
def variant_props(props: Path, cube: str, size_scale: float = 1.0, mass_scale: float = 1.0) -> Path:
    """Copy of the props file (same folder, for relative asset paths) with the cube's box and mass scaled.
    Mass goes through the MJCF and a recompile: patching model.body_mass after compiling leaves MuJoCo's
    compile-time constants (body_invweight0 etc., used for constraint softness) at the old mass, and the
    cube is ejected on first pad contact at 5x (mj_setConst does not make it equivalent either)."""
    spec = mujoco.MjSpec.from_file(str(props))
    b = spec.body(cube)
    m0 = sum(float(g.mass) for g in b.geoms) or float(b.mass)
    for g in b.geoms:
        g.size = np.asarray(g.size) * size_scale
        if mass_scale != 1.0:
            g.mass = float(g.mass) * mass_scale
    if mass_scale != 1.0 and not any(float(g.mass) for g in b.geoms):
        b.mass = m0 * mass_scale
    out = props.with_name(f"_pick_sim_{os.getpid()}.xml")
    out.write_text(spec.to_xml())
    return out


def build(props, meta, arm, cube, params):
    p = Path(props)
    tmp = None
    if params.get("size_scale", 1.0) != 1.0 or params.get("mass_scale", 1.0) != 1.0:
        p = tmp = variant_props(p, cube, params.get("size_scale", 1.0), params.get("mass_scale", 1.0))
    try:
        closure = dict(meta.get("gripper_closure", {}))
        closure[arm] = 0.0
        model, data = scene.build(p, q=meta["q"], gripper_closure=closure, wrist_calibration=False,
                                  head_calibration=True)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)
    cid = model.body(f"{scene.PROPS_ID}_{cube}").id
    g = model.body_geomadr[cid]
    pads = [i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name.startswith(f"gripper{arm}_")
            and "pad" in model.geom(i).name]
    desk = [i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name == f"{scene.PROPS_ID}_desk"]
    if "grip_force" in params:
        apply_gripper_force(model, params["grip_force"])
    if "cube_mu" in params:
        model.geom_friction[g, 0] = params["cube_mu"]
    if "pad_mu" in params:
        model.geom_friction[pads, 0] = params["pad_mu"]
    if "desk_mu" in params:
        model.geom_friction[desk, 0] = params["desk_mu"]
    if "torsion" in params:  # pads have priority: their condim / torsional friction apply to pad-cube contacts
        model.geom_condim[pads] = 4
        model.geom_friction[pads, 1] = params["torsion"]
    if "solref_tc" in params:
        model.geom_solref[g, 0] = params["solref_tc"]
        model.geom_solref[pads, 0] = params["solref_tc"]
    if "solref_damp" in params:
        model.geom_solref[g, 1] = params["solref_damp"]
    if "solimp_width" in params:
        model.geom_solimp[g, 2] = params["solimp_width"]
        model.geom_solimp[pads, 2] = params["solimp_width"]
    mujoco.mj_forward(model, data)
    return model, data, f"{scene.PROPS_ID}_{cube}"


SWEEP = {
    "nominal": [{}],
    "mass_scale": [{"mass_scale": s} for s in (0.25, 0.5, 2, 5, 10)],
    "cube_mu": [{"cube_mu": v} for v in (0.1, 0.3, 0.5, 1.2)],
    "pad_mu": [{"pad_mu": v} for v in (0.1, 0.2, 0.3, 0.5, 1.0)],
    "desk_mu": [{"desk_mu": v} for v in (0.1, 0.3, 1.0)],
    "torsion": [{"torsion": v} for v in (0.0, 0.01, 0.05)],
    "size_scale": [{"size_scale": s} for s in (0.9, 0.95, 1.05, 1.1)],
    "pos_err_x": [{"offset": (d, 0.0)} for d in (-0.01, -0.005, 0.005, 0.01)],
    "pos_err_y": [{"offset": (0.0, d)} for d in (-0.015, -0.01, -0.005, 0.005, 0.01, 0.015)],
    "solref_tc": [{"solref_tc": v} for v in (0.002, 0.01, 0.02)],
    "solref_damp": [{"solref_damp": v} for v in (0.3, 0.6)],
    "solimp_width": [{"solimp_width": v} for v in (0.0001, 0.01)],
    "grip_force": [{"grip_force": v} for v in (5, 10, 20, 100, None)],  # N per pad; None = RCS's uncapped servo
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("props", type=Path)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--cube", default="red_block")
    ap.add_argument("--arm", default="left")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--only", nargs="+", help="with --sweep: only these parameter groups (nominal always runs)")
    ap.add_argument("--video", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    meta = json.loads((a.inputs / "meta.json").read_text())
    groups = SWEEP if a.sweep else {"nominal": [{}]}
    if a.only:
        groups = {k: v for k, v in groups.items() if k == "nominal" or k in a.only}
    res = {"props": str(a.props.resolve()), "inputs": str(a.inputs.resolve()), "cube": a.cube, "arm": a.arm,
           "stamp": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": {}}
    for gname, variants in groups.items():
        for params in variants:
            p = {k: v for k, v in params.items() if k not in ("offset", "grasp_ctrl")}
            model, data, body = build(a.props, meta, a.arm, a.cube, p)
            r = run_pick(model, data, a.arm, body, offset=params.get("offset", (0, 0)),
                         grasp_ctrl=params.get("grasp_ctrl", 255.0),
                         video=a.video if (gname == "nominal" and a.video) else None)
            key = gname if not params else f"{gname}={list(params.values())[0]}"
            res["runs"][key] = {"params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}, **r}
            print(f"{key:24s} ok={str(r['success']):5s} lift {r['lifted_mm']:6.1f}  push {r['push_mm']:5.2f} "
                  f"(z {r['push_z_mm']:+5.2f})  slip {r['slip_mm']:5.2f}  tilt {r['tilt_deg']:5.2f}  "
                  f"pads {r['pad_distance_mm']:5.1f}  close {r['close_s']:4.2f}s  z+{r['grasp_above_centre_mm']:4.1f}  track {r['track_err_mm']:4.1f}  ik {r['ik_err_mm']}", flush=True)
    out = a.out or (a.props.parent / "pick_sim.json")
    out.write_text(json.dumps(res, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
