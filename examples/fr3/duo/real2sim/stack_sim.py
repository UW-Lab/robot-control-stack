"""Scripted sim stack: pick one props cube and place it on another, rendered to mp4 for inspection. No robot.

Same scene and grasp as pick_sim.py (calibrated duo, capture q, 50 N grip, grasp height from a sim-only test
close in the air at the start pose). The other arm stays where it was captured, possibly parked right above the
source, so the moving arm keeps low near the source: start -> lane (LOW above the grasp height, at LANE_Y) ->
slide in over the source -> descend -> grasp -> lift LOW -> slide out to the lane -> carry above the target (hand
turned about z so the faces line up) -> lower until the held cube is PLACE_GAP above the target's top -> open ->
retreat up -> return to the start q. Every joint-space segment (what libfranka's joint motion follows) is
checked with plan_check.Clearance (>= 5 cm to the other arm and the mount) and, for straight moves, the hand
stays within 1 cm of the line; failing segments get IK via points. The plan (joint waypoints + gripper
commands) goes to stack.json for stack_real.py; plan_ok needs a stack, no unexpected contacts and the clearance.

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
from plan_check import MIN_CLEARANCE_M, Clearance  # noqa: E402

LOW = 0.04  # travel height above the grasp height near the source (the other arm may be parked above it)
LANE_Y = -0.05  # y of the low lane the hand enters / leaves the source along
RETREAT = 0.10  # straight up after releasing
MAX_DEVIATION = 0.01  # straight segments: hand within this of the straight line
SECONDS_PER_RAD = 7.2  # sim segment duration ~ libfranka at speed factor 0.1 (min-jerk peak 1.9x mean)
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
    # the arm/gripper may touch the source cube only; anything else (desk, target, track, the other arm) is
    # recorded per phase, since the real run replays these joint paths
    own = np.array([model.body(model.body_rootid[b]).name.startswith((f"robot{arm}", f"gripper{arm}")) or
                    P._under(model, b, model.body(f"robot{arm}_fr3_link0").id) for b in range(model.nbody)])
    bad_contacts: dict = {}
    plan = {"arm": arm, "q_start": data.qpos[qadr].tolist(), "steps": []}

    def check_contacts():
        for k in range(data.ncon):
            c = data.contact[k]
            b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
            if own[b1] == own[b2] or c.dist > 0:
                continue
            other = b2 if own[b1] else b1
            if other == sid:
                continue
            key = f"{phase['label']}: {model.body(b1).name} - {model.body(b2).name}"
            bad_contacts[key] = max(bad_contacts.get(key, 0.0), round(-float(c.dist) * 1e3, 2))

    def step(seconds, path=None, label=None):
        if label:
            phase["label"] = label
        n = int(round(seconds / dt))
        for i in range(n):
            if path is not None:
                data.ctrl[act] = path[min(i, len(path) - 1)]
            mujoco.mj_step(model, data)
            if i % 5 == 0:
                check_contacts()
            rec.maybe(phase["label"])

    def move(q0, q1, seconds, label, record=True, name=None):
        step(seconds, P.minjerk(q0, q1, seconds, dt), label)
        if record:
            plan["steps"].append({"name": name or label, "kind": "arm", "q": np.asarray(q1).tolist()})
        return q1

    def gripper(cmd, label):
        plan["steps"].append({"name": label, "kind": "gripper", "command": cmd})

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
    q_start, q_other = data.qpos[qadr].copy(), data.qpos[oq].copy()
    p_start, R_now, fdir = P.tcp(model, data, arm)
    R_grasp = P.grasp_orientation(R_now, fdir, data.xmat[sid].reshape(3, 3))
    C = Clearance(model, data, arm)
    fk_d = mujoco.MjData(model)
    fk_d.qpos[:] = data.qpos

    def fk(q):
        fk_d.qpos[qadr] = q
        mujoco.mj_kinematics(model, fk_d)
        return P.tcp(model, fk_d, arm)[0]

    # sim-only: test close in the air at the start pose. How far the fingertips swing below the open pad centre
    # does not depend on where the hand is, and it sets the grasp height (fingertips clear the desk).
    z_open = p_start[2]
    data.ctrl[gact] = 255.0
    drop, tt = 0.0, data.time
    while data.time - tt < 1.5:
        step(0.01, label="test close (sim only)")
        drop = max(drop, z_open - P.lowest_gripper_point(model, data, arm))
        if np.linalg.norm(P.tcp(model, data, arm)[2]) < 2 * hs:
            break
    data.ctrl[gact] = 0.0
    step(1.0, label="open (sim only)")
    grasp_z = max(s0[2], (s0[2] - hs) + P.FINGER_CLEARANCE + drop)
    low_z = grasp_z + LOW  # travel height near the source (the other arm may be parked above it)

    clear_log = []

    def plan_to(q_from, pos, R, label, straight):
        """IK to pos/R, split the joint-space segment until it keeps MIN_CLEARANCE to the other arm and the
        mount and (straight segments) the hand stays within MAX_DEVIATION of the straight line."""
        pos = np.asarray(pos, float)
        fk_d.qpos[:] = data.qpos  # current finger state: the pad centre moves ~6-13 mm as the fingers close
        q_goal, e = P.ik(model, data, arm, pos, R, q_from, iters=600)
        if e > 1e-3:
            raise RuntimeError(f"{label}: IK failed ({e * 1e3:.1f} mm)")

        def ok(qa, qb, pa, pb):
            c, pair = C.path(qa, qb, q_other)
            dev = 0.0
            if straight:
                ab = pb - pa
                for u in np.linspace(0, 1, 9):
                    x = fk(qa + u * (qb - qa)) - pa
                    t = np.clip(x @ ab / max(ab @ ab, 1e-12), 0, 1)
                    dev = max(dev, float(np.linalg.norm(x - t * ab)))
            return c, pair, dev

        def refine(qa, qb, pa, pb, depth):
            c, pair, dev = ok(qa, qb, pa, pb)
            if (c >= MIN_CLEARANCE_M and dev <= MAX_DEVIATION) or depth >= 5:
                return [(qb, c, pair, dev)]
            pm = 0.5 * (pa + pb)
            qm, em = P.ik(model, data, arm, pm, R, 0.5 * (qa + qb), iters=600)
            if em > 1e-3:
                return [(qb, c, pair, dev)]
            return refine(qa, qm, pa, pm, depth + 1) + refine(qm, qb, pm, pb, depth + 1)

        segs = refine(np.asarray(q_from, float), q_goal, fk(q_from), pos, 0)
        for k, (q1, c, pair, dev) in enumerate(segs):
            clear_log.append({"step": label, "part": k, "min_clearance_m": round(c, 4), "closest": pair,
                              "hand_deviation_mm": round(dev * 1e3, 1)})
        return [x[0] for x in segs]

    def go(q_from, pos, R, label, straight=False):
        q = q_from
        for k, q1 in enumerate(plan_to(q_from, pos, R, label, straight)):
            dur = max(1.0, SECONDS_PER_RAD * float(np.abs(q1 - q).max()))
            q = move(q, q1, dur, label, name=f"{label}" if k == 0 else f"{label}.{k}")
        step(0.3, label=label)
        return q

    q = q_start
    lane = np.array([s0[0], LANE_Y, low_z])
    q = go(q, lane, R_grasp, "to lane")
    q = go(q, [s0[0], s0[1], low_z], R_grasp, "slide in", straight=True)
    q = go(q, [s0[0], s0[1], grasp_z], R_grasp, "descend", straight=True)
    close_s = close_until_still(255.0, "grasp")
    gripper("grasp", "grasp")
    p_h, R_h, _ = P.tcp(model, data, arm)
    off_hand = R_h.T @ (data.xpos[sid] - p_h)  # held cube centre in the hand frame
    q = go(q, p_h + [0, 0, low_z - grasp_z], R_h, "lift", straight=True)
    q = go(q, [p_h[0], LANE_Y, low_z], R_h, "slide out", straight=True)

    # --- carry: turn about z so the faces line up, held cube's bottom CARRY_CLEAR above the target's top
    d_yaw = face_yaw_delta(data.xmat[sid].reshape(3, 3), data.xmat[tid].reshape(3, 3))
    R_place = P.rot_z(d_yaw) @ R_h
    t_now = data.xpos[tid].copy()

    def hand_for(cube_centre):
        return cube_centre - R_place @ off_hand

    q = go(q, hand_for(t_now + [0, 0, ht + hs + CARRY_CLEAR]), R_place, "carry")
    # re-read the held cube's offset (it may have shifted in the grasp) and the target's pose
    p_h, R_h, _ = P.tcp(model, data, arm)
    off_hand = R_h.T @ (data.xpos[sid] - p_h)
    R_place = R_h
    t_now = data.xpos[tid].copy()
    q = go(q, hand_for(t_now + [0, 0, ht + hs + PLACE_GAP]), R_place, "lower", straight=True)
    before_release = data.xpos[sid].copy()
    data.ctrl[gact] = 0.0
    step(1.0, label="release")
    gripper("open", "release")
    p_r, R_r, _ = P.tcp(model, data, arm)
    q = go(q, p_r + [0, 0, RETREAT], R_r, "retreat", straight=True)
    c, pair = C.path(q, q_start, q_other)
    clear_log.append({"step": "return", "part": 0, "min_clearance_m": round(c, 4), "closest": pair, "hand_deviation_mm": 0.0})
    q = move(q, q_start, max(1.0, SECONDS_PER_RAD * float(np.abs(q_start - q).max())), "return")
    step(2.0, label="settle")
    e = e_above = e_place = 0.0  # IK is checked inside plan_to (raises above 1 mm)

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
        "grasp_close_s": round(close_s, 2), "grasp_opening_mm": round(2 * hs * 1e3, 1), "fingertip_drop_mm": round(drop * 1e3, 1),
        "min_clearance_m": round(min(x["min_clearance_m"] for x in clear_log), 4),
        "clearance": clear_log,
        "yaw_turn_deg": round(float(np.degrees(d_yaw)), 2),
        "sim_seconds": round(float(data.time), 2),
        "unexpected_contacts_mm": bad_contacts,
        "plan": plan,
    }
    plan["q_other"] = q_other.tolist()
    res["plan_ok"] = bool(res["stacked"] and not bad_contacts and res["min_clearance_m"] >= MIN_CLEARANCE_M)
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
