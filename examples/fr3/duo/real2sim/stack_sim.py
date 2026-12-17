"""Scripted sim stack: pick one props cube and place it on another, rendered to mp4 for inspection. No robot.

Same scene and grasp as pick_sim.py (calibrated duo, capture q, 50 N grip, grasp height from a test close in
the air). Sequence with the chosen arm: above the source cube -> grasp -> lift -> carry above the target cube
(hand turned about z so the held cube's faces line up with the target's) -> lower until the held cube is
PLACE_GAP above the target's top -> open -> retreat up -> settle with the hand away.

Measured: the stacked cube's centre offset from the target's top centre (xy), the gap between them (z),
the yaw misalignment, whether the stack still stands after settling, and how far the target cube was disturbed.
The video shows the head camera (calibrated pose) next to a close-up side view.

    python stack_sim.py runs/<run>/props.xml --inputs runs/<run>/inputs [--source red_block]
        [--target green_block] [--arm right] [--out runs/<run>/stack]   -> stack.mp4, stack.json, stills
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

import pick_sim as P  # noqa: E402

APPROACH = 0.10  # above the source before descending, and the lift height
CARRY_CLEAR = 0.06  # held cube's bottom above the target's top while carrying in
PLACE_GAP = 0.002  # held cube's bottom above the target's top when releasing
FPS = 30
W, H = 640, 480


def yaw_of(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def face_yaw_delta(R_held, R_target):
    """Smallest turn about world z that lines the held cube's side faces up with the target's (mod 90 deg)."""
    d = yaw_of(R_target) - yaw_of(R_held)
    return float((d + np.pi / 4) % (np.pi / 2) - np.pi / 4)


class Recorder:
    def __init__(self, model, data, focus):
        self.model, self.data = model, data
        self.r = mujoco.Renderer(model, H, W)
        self.opt = mujoco.MjvOption()
        for name in ("head_zed_mini", "duo_mount_base"):  # the head camera sits inside these (see check.py)
            root = model.body(name).id
            sub = [b for b in range(model.nbody) if P._under(model, b, root)]
            model.geom_group[np.isin(model.geom_bodyid, sub)] = 5
        self.opt.geomgroup[5] = 0
        self.side = mujoco.MjvCamera()
        self.side.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.side.lookat[:] = focus
        self.side.distance, self.side.azimuth, self.side.elevation = 0.55, 200.0, -22.0
        self.frames, self.next_t = [], 0.0

    def maybe(self, label: str):
        if self.data.time + 1e-9 < self.next_t:
            return
        self.next_t = self.data.time + 1.0 / FPS
        self.r.update_scene(self.data, camera="head", scene_option=self.opt)
        a = self.r.render().copy()
        self.r.update_scene(self.data, camera=self.side, scene_option=self.opt)
        b = self.r.render().copy()
        f = np.hstack([a, b])
        import cv2
        cv2.putText(f, f"t {self.data.time:5.2f} s  {label}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        self.frames.append(f)

    def write(self, path: Path):
        import cv2
        h, w = self.frames[0].shape[:2]
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
        for f in self.frames:
            vw.write(f[:, :, ::-1])
        vw.release()
        # OpenCV writes mp4v, which browsers and many players do not open: re-encode to H.264 if ffmpeg exists
        import shutil
        import subprocess
        if shutil.which("ffmpeg"):
            tmp = path.with_name(path.stem + "_h264.mp4")
            r = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), "-c:v", "libx264",
                                "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(tmp)])
            if r.returncode == 0:
                tmp.replace(path)


def run_stack(model, data, arm, source, target, out: Path):
    qadr, vadr, act = P._arm_ids(model, arm)
    other = "right" if arm == "left" else "left"
    oq, _, oact = P._arm_ids(model, other)
    dt = model.opt.timestep
    sid, tid = model.body(source).id, model.body(target).id
    gact = model.actuator(f"gripper{arm}_fingers_actuator").id
    data.ctrl[oact] = data.qpos[oq]
    data.ctrl[act] = data.qpos[qadr]
    data.ctrl[gact] = 0.0
    rec = Recorder(model, data, 0.5 * (data.xpos[sid] + data.xpos[tid]))
    phase = {"label": "start"}

    def step(seconds, path=None, label=None):
        if label:
            phase["label"] = label
        n = int(round(seconds / dt))
        for i in range(n):
            if path is not None:
                data.ctrl[act] = path[min(i, len(path) - 1)]
            mujoco.mj_step(model, data)
            rec.maybe(phase["label"])

    def move(q0, q1, seconds, label):
        step(seconds, P.minjerk(q0, q1, seconds, dt), label)
        return q1

    def close_until_still(ctrl, label, max_s=3.0):
        data.ctrl[gact] = ctrl
        t0, prev = data.time, None
        while data.time - t0 < max_s:
            step(0.1, label=label)
            gap = float(np.linalg.norm(P.tcp(model, data, arm)[2]))
            if prev is not None and abs(gap - prev) < 1e-4 and data.time - t0 > 0.3:
                break
            prev = gap
        return data.time - t0

    step(0.5, label="settle")
    s0, t0 = data.xpos[sid].copy(), data.xpos[tid].copy()
    hs = float(model.geom_size[model.body_geomadr[sid]][2])
    ht = float(model.geom_size[model.body_geomadr[tid]][2])
    p_now, R_now, fdir = P.tcp(model, data, arm)
    R_grasp = P.grasp_orientation(R_now, fdir, data.xmat[sid].reshape(3, 3))
    q = data.qpos[qadr].copy()

    # --- pick (as pick_sim.run_pick)
    q_pre, e = P.ik(model, data, arm, s0 + [0, 0, APPROACH], R_grasp, q, iters=600)
    q = move(q, q_pre, 2.0, "approach")
    z_open = P.tcp(model, data, arm)[0][2]
    data.ctrl[gact] = 255.0
    drop, tt = 0.0, data.time
    while data.time - tt < 1.5:
        step(0.01, label="test close (fingertip arc)")
        drop = max(drop, z_open - P.lowest_gripper_point(model, data, arm))
        if np.linalg.norm(P.tcp(model, data, arm)[2]) < 2 * hs:
            break
    data.ctrl[gact] = 0.0
    step(1.0, label="open")
    g_target = s0 + [0.0, 0.0, max(0.0, (s0[2] - hs) + P.FINGER_CLEARANCE + drop - s0[2])]
    q_g, _ = P.ik(model, data, arm, g_target, R_grasp, q_pre)
    q = move(q, q_g, 1.5, "descend")
    step(0.3, label="descend")
    close_s = close_until_still(255.0, "grasp")
    p_h, R_h, _ = P.tcp(model, data, arm)
    off_hand = R_h.T @ (data.xpos[sid] - p_h)  # held cube centre in the hand frame
    q_lift, _ = P.ik(model, data, arm, p_h + [0, 0, APPROACH], R_h, q)
    q = move(q, q_lift, 1.5, "lift")

    # --- carry: turn about z so the faces line up, held cube's bottom CARRY_CLEAR above the target's top
    d_yaw = face_yaw_delta(data.xmat[sid].reshape(3, 3), data.xmat[tid].reshape(3, 3))
    R_place = P.rot_z(d_yaw) @ R_h
    t_now = data.xpos[tid].copy()

    def hand_for(cube_centre):
        return cube_centre - R_place @ off_hand

    above = t_now + [0, 0, ht + hs + CARRY_CLEAR]
    q_above, e_above = P.ik(model, data, arm, hand_for(above), R_place, q, iters=600)
    q = move(q, q_above, 2.5, "carry")
    step(0.3, label="carry")
    # re-read the held cube's offset (it may have shifted in the grasp) and the target's pose
    p_h, R_h, _ = P.tcp(model, data, arm)
    off_hand = R_h.T @ (data.xpos[sid] - p_h)
    R_place = R_h
    t_now = data.xpos[tid].copy()
    place = t_now + [0, 0, ht + hs + PLACE_GAP]
    q_place, e_place = P.ik(model, data, arm, hand_for(place), R_place, q)
    q = move(q, q_place, 2.0, "lower")
    step(0.3, label="lower")
    before_release = data.xpos[sid].copy()
    data.ctrl[gact] = 0.0
    step(1.0, label="release")
    p_r, R_r, _ = P.tcp(model, data, arm)
    q_up, _ = P.ik(model, data, arm, p_r + [0, 0, APPROACH], R_r, q)
    q = move(q, q_up, 1.5, "retreat")
    step(2.0, label="settle")

    s1, t1 = data.xpos[sid].copy(), data.xpos[tid].copy()
    Rs, Rt = data.xmat[sid].reshape(3, 3), data.xmat[tid].reshape(3, 3)
    rel = Rt.T @ (s1 - t1)  # source centre in the target's frame
    up_s = float(np.degrees(np.arccos(np.clip(abs(Rs[2, 2]), -1, 1))))
    res = {
        "stacked": bool(abs(rel[2] - (ht + hs)) < 0.005 and np.hypot(rel[0], rel[1]) < min(hs, ht) and up_s < 10),
        "xy_offset_mm": round(float(np.hypot(rel[0], rel[1])) * 1e3, 2),
        "xy_offset_in_target_frame_mm": [round(float(v) * 1e3, 2) for v in rel[:2]],
        "z_gap_mm": round(float(rel[2] - (ht + hs)) * 1e3, 2),
        "yaw_misalignment_deg": round(abs(np.degrees(face_yaw_delta(Rs, Rt))), 2),
        "source_tilt_deg": round(up_s, 2),
        "target_moved_mm": round(float(np.linalg.norm(t1 - t0)) * 1e3, 2),
        "drop_at_release_mm": round(float(before_release[2] - s1[2]) * 1e3, 2),
        "grasp_close_s": round(close_s, 2), "fingertip_drop_mm": round(drop * 1e3, 1),
        "ik_err_mm": {"pre": round(e * 1e3, 2), "above": round(e_above * 1e3, 2), "place": round(e_place * 1e3, 2)},
        "yaw_turn_deg": round(float(np.degrees(d_yaw)), 2),
        "sim_seconds": round(float(data.time), 2),
    }
    out.mkdir(parents=True, exist_ok=True)
    rec.write(out / "stack.mp4")
    import cv2
    for k, i in (("start", 0), ("held", len(rec.frames) * 11 // 20), ("end", -1)):
        cv2.imwrite(str(out / f"stack_{k}.png"), rec.frames[i][:, :, ::-1])
    res["video"] = str(out / "stack.mp4")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("props", type=Path)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--source", default="red_block")
    ap.add_argument("--target", default="green_block")
    ap.add_argument("--arm", default="right")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    meta = json.loads((a.inputs / "meta.json").read_text())
    model, data, src = P.build(a.props, meta, a.arm, a.source, {})
    tgt = f"{src.split('_', 1)[0]}_{a.target}"
    out = a.out or (a.props.parent / "stack")
    res = run_stack(model, data, a.arm, src, tgt, out)
    res.update(props=str(a.props.resolve()), inputs=str(a.inputs.resolve()), arm=a.arm, source=a.source,
               target=a.target, stamp=time.strftime("%Y-%m-%d %H:%M:%S"),
               masses_kg={a.source: float(model.body_mass[model.body(src).id]),
                          a.target: float(model.body_mass[model.body(tgt).id])})
    (out / "stack.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
