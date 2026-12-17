"""Two-arm sim task: one arm nudges a ball across the desk, the other reacts to what the head camera sees,
catches it and picks it up. No robot.

Same scene machinery as stack_sim.py (calibrated duo, capture q, 50 N grip). Default: the right arm pushes the
baseball in +y (to the left), the left arm catches and grasps it.

  1. pusher (right): fingers closed, closing axis across the path so the closed fingertips' edges meet the
     ball at its centre height; pre-push PUSH_GAP behind the ball; one straight push of PUSH_CONTACT past
     first contact at the push speed factor.
  2. catcher (left) waits at a ready pose above the path (fingers across it at CATCH_GAP_MM, fingertips
     READY_HEIGHT above the ball: the ball rolls under freely). It knows nothing of the push: it reacts to the
     head camera only. ball_tracker.py finds the ball in each depth frame (CAM_FPS, CAM_LATENCY; the robot
     removed with a render of the robot twin); once the ball has passed its speed peak (left the pusher) by
     COMMIT_AFTER_PEAK it measures the deceleration, predicts where the ball will be when the hand can get
     there (PLAN_DELAY + the move's duration at REACT_SPEED), and drops the fingers BLOCK_MARGIN ahead of that
     (or of the predicted stop). Rolling ball: it runs into the fingers. Stopped already: they land in front.
  3. pusher backs off and parks; catcher opens fully (85 mm > ball), lowers, aligns and slides over the ball
     where the camera sees it, grasps (50 N), lifts LIFT.

Arm moves follow libfranka's synchronized joint motion (what hw.Franka.set_joint_position runs on the real
arms): per joint dq_max = 2.0/2.0/2.0/2.0/2.5/2.5/2.5 rad/s and ddq_max = 5 rad/s^2, both times the speed
factor, all joints finishing together. So the push speed in sim is the one the real arm would reach.
Every joint segment of either arm is checked with plan_check.Clearance (>= 5 cm to the other arm at its q
at that time, and the mount); straight moves keep the hand within 1 cm of the line (IK via points otherwise).

Physics that matters here (unlike a slow pick): the ball's rolling resistance (MuJoCo condim 6, friction[2],
a length: torque = mu_roll * normal force), its bounce off the fingers (solref damping ratio), sliding
friction, and the push speed. --sweep varies them one at a time.

    python nudge_catch_sim.py runs/<run>/props.xml --inputs runs/<run>/inputs [--ball baseball]
        [--push-speed 0.2] [--react-speed 0.2] [--sweep] [--out runs/<run>/nudge]   -> nudge.mp4, nudge.json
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
from stack_sim import Recorder  # noqa: E402

DQ_MAX = np.array([2.0, 2.0, 2.0, 2.0, 2.5, 2.5, 2.5])  # libfranka example motion generator, rad/s
DDQ_MAX = 5.0  # rad/s^2
SETUP_SPEED = 0.1  # speed factor for every move but the push
CATCH_GAP_MM = 38.0  # catcher finger gap (ball 70.65 mm)
PUSH_GAP = 0.012  # pusher face to ball before the push
PUSH_CONTACT = 0.05  # push this far past first contact
CAM_FPS = 30.0  # head camera (ZED Mini) frame rate for the tracker
CAM_LATENCY = 0.07  # [s] exposure to tracker result
CAM_NOISE = 0.004  # [m] depth noise per pixel (+ half that as a per-frame offset); the sim render is exact
GATE_JOINT_MARGIN = 0.1  # [rad] a reaction move closer than this to a joint limit is not executed
JOINT_MARGIN = 0.3  # [rad] keep every joint this far from its limit when choosing hand orientations
CAM_W, CAM_H = 640, 360  # tracker image (the ZED's 1280x720 halved)
PLAN_DELAY = 0.10  # [s] from the measurement to the catcher's motion starting (IK, clearance, command)
REACT_SPEED = 0.2  # catcher speed factor for the reaction move (<= 0.2, as every real move so far)
READY_AHEAD = 0.20  # catcher ready pose: pad centre this far ahead of the ball's start along the push
READY_HEIGHT = 0.05  # ... with its fingertips this far above the ball's top (the ball rolls under freely)
BLOCK_MARGIN = 0.015  # fingers' near edge this far ahead of where the ball is predicted to be on arrival
COMMIT_AFTER_PEAK = 0.15  # [s] of roll after the speed peak (the ball left the pusher) before committing
MAX_WATCH = 2.0  # [s] after motion onset: commit anyway
DECEL_PRIOR = 0.25  # [m/s^2] roll deceleration until it is measured
DECEL_MIN = 0.05
DECEL_BIAS = 0.85  # scale on the measured deceleration: errs toward landing ahead of the ball, not on it
HIGH = 0.10  # transit height above the ball top
LIFT = 0.10
FINGER_CLEARANCE = 0.004
GRASP_BELOW = 0.003  # pads close this far below the ball's equator (above it the ball squeezes out downward)
PAD_SOLREF = 0.002  # [s] pad contact time constant, see build()
PAD_ROLL = 0.002  # [m] Robotiq pad rolling friction (contact patch), see build()
PARK_BACK = 0.12  # after the push the pusher backs off this far against the push, high, out of the catcher's way
MAX_DEVIATION = 0.01
OPEN_GAP_MM = 85.0


def franka_profile(q0, q1, speed: float, dt: float) -> np.ndarray:
    """Joint path of a synchronized trapezoidal motion (every joint: v <= speed*DQ_MAX, a <= speed*DDQ_MAX,
    all finishing together), like libfranka's example joint motion generator."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = np.abs(q1 - q0)
    if d.max() < 1e-9:
        return q1[None]
    vmax, amax = speed * DQ_MAX, speed * DDQ_MAX

    def duration(dist, v, a):
        if dist <= v * v / a:  # triangular
            return 2 * np.sqrt(dist / a)
        return dist / v + v / a

    T = max(duration(di, vi, amax) for di, vi in zip(d, vmax))
    # the slowest joint's normalized profile, applied to all (same shape, scaled distance)
    k = int(np.argmax([duration(di, vi, amax) for di, vi in zip(d, vmax)]))
    dk, vk = d[k], vmax[k]
    if dk <= vk * vk / amax:
        ta, vp = T / 2, amax * T / 2
    else:
        ta, vp = vk / amax, vk
    t = np.arange(0, T + dt, dt)
    s = np.where(t < ta, 0.5 * amax * t**2,
                 np.where(t < T - ta, 0.5 * amax * ta**2 + vp * (t - ta),
                          dk - 0.5 * amax * np.clip(T - t, 0, None) ** 2))
    s = np.clip(s / dk, 0, 1)
    return q0 + (q1 - q0) * s[:, None]


def orientation(R_now, finger_dir, closing_world):
    """Hand straight down, closing axis along closing_world (horizontal), the sign nearest the current one."""
    a = np.array([0.0, 0.0, 1.0])
    b = R_now.T @ finger_dir
    b = b - (b @ a) * a
    b /= np.linalg.norm(b)
    n = np.asarray(closing_world, float)
    n = n / np.linalg.norm(n)
    if n[:2] @ finger_dir[:2] < 0:
        n = -n
    A = np.array([0.0, 0.0, -1.0])
    return np.column_stack([A, n, np.cross(A, n)]) @ np.column_stack([a, b, np.cross(a, b)]).T


def gap_ctrl(gap_mm: float) -> float:
    """Robotiq actuator ctrl for a pad gap (sim_gripper's width map: linear in ctrl between 85 mm and 0)."""
    from sim_gripper import CTRL_CLOSED, CTRL_OPEN
    w = np.clip(gap_mm / OPEN_GAP_MM, 0, 1)
    return float(CTRL_CLOSED + (CTRL_OPEN - CTRL_CLOSED) * w)


def build(props, meta, ball, params):
    """scene.build with both grippers open + one-at-a-time physics variants on the ball (MJCF-level where
    compile-time constants depend on it)."""
    import scene
    p = Path(props)
    spec = mujoco.MjSpec.from_file(str(p))
    b = spec.body(ball)
    g = next(x for x in b.geoms if x.type == mujoco.mjtGeom.mjGEOM_SPHERE)
    if "mu_roll" in params:
        # MuJoCo uses the larger of the two geoms' coefficients per contact, so the surfaces the ball rolls on
        # (desk, track; astra gave the desk 0.001) get the same rolling value, or they set the floor
        g.condim = 6
        g.friction = [g.friction[0], g.friction[1], params["mu_roll"]]
        for other in spec.geoms:
            if other is not g:
                other.friction = [other.friction[0], other.friction[1], params["mu_roll"]]
    if "mu_slide" in params:
        g.friction = [params["mu_slide"], g.friction[1], g.friction[2]]
    if "bounce_damping" in params:  # solref damping ratio: 1 = critically damped (no bounce), lower = bouncier
        g.solref = [0.004, params["bounce_damping"]]
    tmp = p.with_name(f"_nudge_{os.getpid()}.xml")
    tmp.write_text(spec.to_xml())
    try:
        model, data = scene.build(tmp, q=meta["q"], gripper_closure={"left": 0.0, "right": 0.0},
                                  wrist_calibration=False)
    finally:
        tmp.unlink(missing_ok=True)
    # Robotiq pads: priority 1 + condim 3 in the gripper model, so a pad contact has no torsional or rolling
    # friction, and a sphere held by two point contacts spins and rolls along the pads and drops out on the lift
    # (a cube's face contact hides this). Real silicone pads touch over a patch that resists both: condim 6 with
    # the pads' own torsional coefficient (5 mm) and PAD_ROLL rolling (both are lengths ~ patch size).
    for a in ("left", "right"):
        for side in ("left", "right"):
            for g in P._pad_geoms(model, a, side):
                model.geom_condim[g] = params.get("pad_condim", 6)
                model.geom_friction[g][2] = params.get("pad_roll", PAD_ROLL)
                # stiffer contact time constant: at the model's 4 ms a squeezed sphere creeps down and sideways
                # through the soft friction constraint at a few cm/s with 50 N on 1.4 N (pad friction 0.6-0.7),
                # which a real pad does not do; 2 ms (2x the timestep) holds it
                model.geom_solref[g][0] = params.get("pad_solref", PAD_SOLREF)
    if params.get("level_desk", True):
        # gravity normal to the touched desk plane, i.e. the desk is level and the duo world frame is what is
        # tilted (desk normal 1.3 deg off world z). Supporting that: the arm dynamics fits put real gravity
        # 1.0-1.2 deg off each arm's model frame (matching/reports/fit_tilt_*.json), the ZED IMU puts it
        # 1.2-1.4 deg off world z (zed_gravity.py), and the ball sits still. With world-z gravity instead the
        # desk is a 1.3 deg slope (0.22 m/s^2 along +x) and the ball veers off the path.
        n = np.asarray(scene.load_table_plane()["normal_world"], float)
        model.opt.gravity[:] = -9.81 * n / np.linalg.norm(n)
        mujoco.mj_forward(model, data)
    return model, data, f"props_{ball}"


def run(model, data, ball, pusher="right", catcher="left", push_speed=0.2, react_speed=REACT_SPEED,
        ready_ahead=READY_AHEAD, ready_height=READY_HEIGHT, cam_noise=CAM_NOISE, cam_latency=CAM_LATENCY,
        seed=0, video: Path | None = None, trace=None):
    import scene
    from ball_tracker import BallTracker, RollEstimator
    dt = model.opt.timestep
    rng = np.random.default_rng(seed)
    bid = model.body(ball).id
    gid = next(g for g in range(model.ngeom) if model.geom_bodyid[g] == bid and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE)
    r = float(model.geom_size[gid][0])
    ids = {a: P._arm_ids(model, a) for a in ("left", "right")}
    gact = {a: model.actuator(f"gripper{a}_fingers_actuator").id for a in ("left", "right")}
    for a in ("left", "right"):
        data.ctrl[ids[a][2]] = data.qpos[ids[a][0]]
        data.ctrl[gact[a]] = 0.0
    q_start = {a: data.qpos[ids[a][0]].copy() for a in ("left", "right")}
    u = np.array([0.0, 1.0, 0.0]) if pusher == "right" else np.array([0.0, -1.0, 0.0])  # push direction
    side = np.cross(u, [0, 0, 1])

    # head camera: the ball tracker sees depth renders (props in geom group 4, the robot twin without them)
    for name in ("head_zed_mini", "duo_mount_base"):  # the head camera sits inside these
        root = model.body(name).id
        model.geom_group[np.isin(model.geom_bodyid, [b for b in range(model.nbody) if _under(model, b, root)])] = 5
    props = [g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name.startswith("props_")]
    model.geom_group[props] = 4
    cam_r = mujoco.Renderer(model, CAM_H, CAM_W)
    cam_r.enable_depth_rendering()
    opt_full, opt_twin = mujoco.MjvOption(), mujoco.MjvOption()
    opt_full.geomgroup[:] = [1, 1, 1, 1, 1, 0]
    opt_twin.geomgroup[:] = [1, 1, 1, 1, 0, 0]
    fpx = 0.5 * CAM_H / np.tan(np.radians(model.cam_fovy[model.camera("head").id]) / 2)
    K = np.array([[fpx, 0, CAM_W / 2], [0, fpx, CAM_H / 2], [0, 0, 1]])
    T_wc = scene.camera_pose_cv(model, data, "head")
    plane = scene.load_table_plane()

    rec = Recorder(model, data, data.xpos[bid] + u * 0.08) if video else None
    if rec:
        rec.opt.geomgroup[4] = 1
        rec.side.distance, rec.side.azimuth, rec.side.elevation = 0.75, 180.0, -25.0
        f_rec = 0.5 * rec.r.height / np.tan(np.radians(model.cam_fovy[model.camera("head").id]) / 2)
        K_rec = np.array([[f_rec, 0, rec.r.width / 2], [0, f_rec, rec.r.height / 2], [0, 0, 1]])
    phase = {"label": "start"}
    speed = {"ball": 0.0}
    clear = {a: Clearance(model, data, a) for a in ("left", "right")}
    plan = {"q_start": {a: q.tolist() for a, q in q_start.items()}, "steps": []}
    clear_log, bad_contacts = [], {}
    arm_body = np.array([_arm_of(model, b) for b in range(model.nbody)])
    fk_d = mujoco.MjData(model)
    react_ref: dict = {}  # the reaction state, once it exists (for the contact check in tick)
    motion: dict[str, list] = {}  # arm -> [joint path, index]: arms move concurrently
    cam = {"on": False, "next": 0.0, "queue": [], "log": [], "tracker": None, "est": None, "hook": None,
           "draw": {}}

    def check_contacts():
        for k in range(data.ncon):
            c = data.contact[k]
            if c.dist > 0:
                continue
            b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
            a1, a2 = arm_body[b1], arm_body[b2]
            if not (a1 or a2) or bid in (b1, b2) or (a1 and a1 == a2):
                continue
            key = f"{phase['label']}: {model.body(b1).name} - {model.body(b2).name}"
            bad_contacts[key] = max(bad_contacts.get(key, 0.0), round(-float(c.dist) * 1e3, 2))

    def camera_tick():
        if not cam["on"] or data.time + 1e-9 < cam["next"]:
            pass
        else:
            cam["next"] = data.time + 1.0 / CAM_FPS
            cam_r.update_scene(data, camera="head", scene_option=opt_full)
            d = cam_r.render().copy()
            if cam_noise > 0:  # per-pixel depth noise + a per-frame offset (ZED-like), on valid pixels
                d = np.where(d > 0, d + rng.normal(0, cam_noise, d.shape) + rng.normal(0, cam_noise / 2), 0.0)
            cam_r.update_scene(data, camera="head", scene_option=opt_twin)
            rd = cam_r.render().copy()
            det = cam["tracker"].detect(d, rd)
            cam["queue"].append((data.time + cam_latency, data.time, det, data.xpos[bid].copy()))
        while cam["queue"] and cam["queue"][0][0] <= data.time + 1e-9:
            _, t_cap, det, truth = cam["queue"].pop(0)
            entry = {"t": round(t_cap, 4), "truth": truth.round(4).tolist()}
            if det is not None:
                cam["est"].add(t_cap, det["p"])
                entry.update(p=det["p"].round(4).tolist(), err_mm=round(float(np.linalg.norm(det["p"] - truth)) * 1e3, 1),
                             pixels=det["pixels"])
                cam["draw"]["ball"] = det["p"]
            cam["log"].append(entry)
            if os.environ.get("NUDGE_DEBUG") == "2" and cam["est"].rest is not None:
                print(f"cam t {t_cap:.3f} p {entry.get('p')} err {entry.get('err_mm')} px {entry.get('pixels')} "
                      f"move {cam['est'].t_move} trav {cam['est'].travelled() * 1e3:.1f}", flush=True)
            if cam["hook"]:
                cam["hook"](t_cap)

    def annotate():
        f = rec.frames[-1]
        import cv2
        for key, color in (("ball", (0, 255, 0)), ("target", (255, 80, 0)), ("pred", (255, 220, 0))):
            pw = cam["draw"].get(key)
            if pw is None:
                continue
            pc = np.linalg.inv(T_wc) @ np.append(pw, 1.0)
            if pc[2] <= 0:
                continue
            uv = K_rec @ (pc[:3] / pc[2])
            cv2.circle(f, (int(uv[0]), int(uv[1])), 10 if key == "ball" else 6, color, 2)
        if cam["draw"].get("text"):
            cv2.putText(f, cam["draw"]["text"], (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    def tick():
        for arm, mv in list(motion.items()):
            path, i = mv
            # the real arm tracks libfranka's trajectory to ~1e-3 rad; the sim servo lags ~0.1 s x velocity
            # (several cm at push speed), so a moving arm follows its profile kinematically
            j = min(i, len(path) - 1)
            data.qpos[ids[arm][0]] = path[j]
            data.qvel[ids[arm][1]] = (path[j] - path[max(j - 1, 0)]) / dt
            data.ctrl[ids[arm][2]] = path[j]
            mv[1] += 1
            if mv[1] >= len(path):
                data.qvel[ids[arm][1]] = 0.0
                del motion[arm]
        mujoco.mj_step(model, data)
        v_ball = float(np.linalg.norm(data.cvel[bid][3:]))
        speed["ball"] = max(speed["ball"], v_ball)
        if speed.get("catch_touch") is None and react_ref.get("state") in ("moving", "arrived"):
            for k in range(data.ncon):
                c = data.contact[k]
                b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
                if c.dist < 0 and bid in (b1, b2) and arm_body[b2 if b1 == bid else b1] == catcher:
                    speed["catch_touch"] = (data.time, v_ball)
                    break
        camera_tick()
        if int(round(data.time / dt)) % 5 == 0:
            check_contacts()
        if rec:
            n0 = len(rec.frames)
            rec.maybe(phase["label"])
            if len(rec.frames) > n0:
                annotate()
        if trace and int(round(data.time / dt)) % 100 == 0:
            trace(model, data, phase["label"])

    def step(seconds, label=None):
        if label:
            phase["label"] = label
        for _ in range(int(round(seconds / dt))):
            tick()

    def fk(arm, q):
        fk_d.qpos[:] = data.qpos
        fk_d.qpos[ids[arm][0]] = q
        mujoco.mj_kinematics(model, fk_d)
        return P.tcp(model, fk_d, arm)[0]

    def plan_to(arm, q_from, pos, R, label, straight, q_others=None, max_depth=5):
        other = "left" if arm == "right" else "right"
        q_others = q_others if q_others is not None else [data.qpos[ids[other][0]].copy()]
        pos = np.asarray(pos, float)
        q_goal, e = P.ik(model, data, arm, pos, R, q_from, iters=600)
        if e > 1e-3:
            raise RuntimeError(f"{label}: IK failed for the {arm} arm ({e * 1e3:.1f} mm)")

        def check(qa, qb, pa, pb):
            c, pair = min((clear[arm].path(qa, qb, qo) for qo in q_others), key=lambda x: x[0])
            dev = 0.0
            if straight:
                ab = pb - pa
                for s_ in np.linspace(0, 1, 9):
                    x = fk(arm, qa + s_ * (qb - qa)) - pa
                    t = np.clip(x @ ab / max(ab @ ab, 1e-12), 0, 1)
                    dev = max(dev, float(np.linalg.norm(x - t * ab)))
            return c, pair, dev

        def refine(qa, qb, pa, pb, depth):
            c, pair, dev = check(qa, qb, pa, pb)
            if (c >= MIN_CLEARANCE_M and dev <= MAX_DEVIATION) or depth >= max_depth:
                return [(qb, c, pair, dev)]
            pm = 0.5 * (pa + pb)
            qm, em = P.ik(model, data, arm, pm, R, 0.5 * (qa + qb), iters=600)
            if em > 1e-3:
                return [(qb, c, pair, dev)]
            return refine(qa, qm, pa, pm, depth + 1) + refine(qm, qb, pm, pb, depth + 1)

        segs = refine(np.asarray(q_from, float), q_goal, fk(arm, q_from), pos, 0)
        lim = model.jnt_range[model.actuator_trnid[ids[arm][2], 0]]
        for k, (qk, c, pair, dev) in enumerate(segs):
            clear_log.append({"arm": arm, "step": label, "part": k, "min_clearance_m": round(c, 4), "closest": pair,
                              "hand_deviation_mm": round(dev * 1e3, 1),
                              "joint_limit_margin_rad": round(float(np.min(np.minimum(qk - lim[:, 0], lim[:, 1] - qk))), 3)})
        return [x[0] for x in segs]

    def record(arm, label, k, q1, spd, n):
        plan["steps"].append({"name": label if k == 0 else f"{label}.{k}", "arm": arm, "kind": "arm",
                              "q": np.asarray(q1).tolist(), "speed": spd, "seconds": round(n * dt, 2)})

    def go(arm, pos, R, label, straight=False, speed_f=SETUP_SPEED, settle=0.2):
        phase["label"] = label
        q = data.ctrl[ids[arm][2]].copy()
        for k, q1 in enumerate(plan_to(arm, q, pos, R, label, straight)):
            path = franka_profile(q, q1, speed_f, dt)
            motion[arm] = [path, 0]
            while arm in motion:
                tick()
            record(arm, label, k, q1, speed_f, len(path))
            q = q1
        step(settle)

    def gripper(arm, gap_mm, label, seconds=1.2):
        data.ctrl[gact[arm]] = 255.0 if gap_mm is None else gap_ctrl(gap_mm)
        step(seconds, label=label)
        plan["steps"].append({"name": label, "arm": arm, "kind": "gripper",
                              "command": "grasp" if gap_mm is None else "width",
                              "width": None if gap_mm is None else round(gap_mm / OPEN_GAP_MM, 4)})

    def facing(arm, R_options, pos, away, yaws=(0.0,)):
        """Of the hand orientations (the closing axis turned 180 deg about vertical, and yawed by `yaws`), the
        one that puts the wrist camera mount furthest along `away` (the D405 sticks out on one side of the
        hand) with every joint >= JOINT_MARGIN from its limit, preferring small yaw; if none has that margin,
        the one with the most."""
        mb = model.body(f"{arm}_d405_mount_base").id
        camg = [g for g in range(model.ngeom) if _under(model, model.geom_bodyid[g], mb)]
        lim = model.jnt_range[model.actuator_trnid[ids[arm][2], 0]]
        cands = []
        for R0 in R_options:
            for yaw in yaws:
                c_, s_ = np.cos(yaw), np.sin(yaw)
                R = np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1]]) @ R0
                q, e = P.ik(model, data, arm, pos, R, data.qpos[ids[arm][0]].copy(), iters=600)
                if e > 1e-3:
                    continue
                fk_d.qpos[:] = data.qpos
                fk_d.qpos[ids[arm][0]] = q
                mujoco.mj_kinematics(model, fk_d)
                margin = float(np.min(np.minimum(q - lim[:, 0], lim[:, 1] - q)))
                cam_off = float((fk_d.geom_xpos[camg].mean(0) - P.tcp(model, fk_d, arm)[0]) @ away)
                cands.append((margin, cam_off - 0.05 * abs(yaw), R, yaw))
        if not cands:
            raise RuntimeError(f"no reachable hand orientation for the {arm} arm at {np.round(pos, 3)}")
        ok = [c for c in cands if c[0] >= JOINT_MARGIN]
        best = max(ok, key=lambda c: c[1]) if ok else max(cands, key=lambda c: c[0])
        yaw_used[arm] = best[3]
        return best[2]

    yaw_used = {}

    def turned(R):
        return np.diag([-1.0, -1.0, 1.0]) @ R  # 180 deg about world z

    def lowest_below_pad(arm):
        return P.tcp(model, data, arm)[0][2] - P.lowest_gripper_point(model, data, arm)

    step(0.5, label="settle")
    b0 = data.xpos[bid].copy()
    floor = _support_top(model, data, bid, b0)  # top of what the ball rests on
    desk = _desk_top(model, data)
    pad_half = float(np.max(model.geom_size[P._pad_geoms(model, catcher, "left")][:, 1]))  # pad half width
    roi_lo = np.minimum(b0 - u * 0.05, b0 + u * 0.40) - np.abs(side) * 0.15
    roi_hi = np.maximum(b0 - u * 0.05, b0 + u * 0.40) + np.abs(side) * 0.15
    cam["tracker"] = BallTracker(K, T_wc, (CAM_H, CAM_W), plane["point_world"], plane["normal_world"], r, roi_lo, roi_hi)
    cam["est"] = RollEstimator()
    cam["on"] = True

    # --- pusher: fingers closed, fingertip edges toward the ball, at ball height behind it
    pP, RP_now, fP = P.tcp(model, data, pusher)
    # closing axis across the path: the closed fingertips' edges push at ball height. (Closing along the path
    # makes the splayed linkage the front face: it hits the ball's upper half, pins it to the desk and drags it.)
    R_push = orientation(RP_now, fP, side)
    R_push = facing(pusher, [R_push, turned(R_push)], b0 - u * 0.08, -u)  # camera away from the catcher
    gripper(pusher, None, "pusher close")
    drop_p = lowest_below_pad(pusher)
    z_push = max(b0[2], floor + FINGER_CLEARANCE + drop_p)
    face = _face_offset(model, data, pusher, u, band=0.8 * r)
    pre = b0 - u * (r + face + PUSH_GAP)
    pre[2] = z_push
    go(pusher, [pre[0], pre[1], b0[2] + r + HIGH], R_push, "pusher to ball")
    go(pusher, pre, R_push, "pusher down", straight=True)

    # --- catcher: ready pose above the path, fingers across it at CATCH_GAP_MM, out of the ball's way
    pC, RC_now, fC = P.tcp(model, data, catcher)
    R_catch = orientation(RC_now, fC, side)
    # camera away from the pusher; a sphere grasps from any yaw, so the hand may yaw off the path's normal to
    # keep joint 7 off its limit (with the camera away it sits near -3.0 of -3.05 rad)
    R_catch = facing(catcher, [R_catch, turned(R_catch)], b0 + u * (ready_ahead + r), u, yaws=(0.0, 0.2, -0.2, 0.4, -0.4))
    gripper(catcher, CATCH_GAP_MM, "catcher fingers")
    drop_c = lowest_below_pad(catcher)
    z_block = max(b0[2], desk + FINGER_CLEARANCE + drop_c)
    ready = b0 + u * ready_ahead
    ready[2] = b0[2] + r + ready_height + drop_c
    go(catcher, ready, R_catch, "catcher ready")
    step(0.5, label="watching")
    seen0 = cam["est"].p[-1] if cam["est"].p else None

    # --- push (pusher's own plan); the catcher only reacts to what the head camera sees
    ft = np.zeros(6)
    gap_meas = min(mujoco.mj_geomDistance(model, data, g, gid, 0.3, ft) for g in P._gripper_geoms(model, pusher))
    end = P.tcp(model, data, pusher)[0] + u * (gap_meas + PUSH_CONTACT)
    end[2] = pre[2]
    q_push0 = data.ctrl[ids[pusher][2]].copy()
    push_segs = plan_to(pusher, q_push0, end, R_push, "push", straight=True)
    push_path = np.concatenate([franka_profile(qa, qb, push_speed, dt) for qa, qb in zip([q_push0] + push_segs[:-1], push_segs)])
    for k, q1 in enumerate(push_segs):
        record(pusher, "push", k, q1, push_speed, len(push_path))
    pusher_qs = [push_path[i] for i in np.linspace(0, len(push_path) - 1, 6).astype(int)]
    react = {"state": "watching", "speeds": [], "t_commit": None, "t_go": None, "path": None}
    react_ref = react

    def on_measurement(t_cap):
        est = cam["est"]
        if react["state"] != "watching" or est.t_move is None or not est.p:
            return
        p, v = est.state()
        react["speeds"].append((t_cap, float(np.linalg.norm(v))))
        ts = np.array([x[0] for x in react["speeds"]])
        ss = np.array([x[1] for x in react["speeds"]])
        k_pk = int(np.argmax(ss))
        since_peak = t_cap - ts[k_pk]
        ball_still = est.still() and est.travelled() > 0.03  # pushed and come to rest already
        if not ball_still and t_cap - est.t_move < MAX_WATCH and (ss[k_pk] < 0.03 or since_peak < COMMIT_AFTER_PEAK):
            return
        # deceleration of the free roll: slope of the speed after the peak (a prior until there are 4 points)
        post = slice(k_pk, None)
        if len(ts[post]) >= 4 and since_peak > 0.05:
            decel = float(-np.polyfit(ts[post] - ts[-1], ss[post], 1)[0])
        else:
            decel = DECEL_PRIOR
        decel_used = max(DECEL_MIN, decel * DECEL_BIAS)
        # where the ball will be when the hand gets there (iterate: the move's duration depends on the target)
        q_now = data.ctrl[ids[catcher][2]].copy()
        t_arr = 0.8
        reach_short = 0.0
        for _ in range(3):
            pred = RollEstimator.predict(p, v, decel_used, (data.time - t_cap) + PLAN_DELAY + t_arr)
            target = pred + u * (r + pad_half + BLOCK_MARGIN)
            target[2] = z_block
            q1, e = P.ik(model, data, catcher, target, R_catch, q_now, iters=600)
            # out of reach: pull the target back toward the ready pose (the ball then meets the fingers sooner)
            while e > 1e-3 and (target - ready)[:2] @ u[:2] > 0.0:
                target = target - u * 0.01
                reach_short += 0.01
                q1, e = P.ik(model, data, catcher, target, R_catch, q_now, iters=600)
            t_arr = len(franka_profile(q_now, q1, react_speed, dt)) * dt
        react["reach_short_m"] = reach_short
        if (target - p) @ u < r + pad_half:  # the reachable block point is behind the ball: no block, pick later
            react.update(state="no block", t_commit=data.time)
            return
        if os.environ.get("NUDGE_DEBUG"):
            print(f"commit t+{t_cap - t_push:.2f}: p {np.round(p, 3)} v {np.round(v, 3)} decel {decel:.3f} used {decel_used:.3f} "
                  f"target {np.round(target, 3)} t_arr {t_arr:.2f} yaw {yaw_used.get(catcher)}", flush=True)
        n_log = len(clear_log)
        segs = plan_to(catcher, q_now, target, R_catch, "catcher react", straight=False, q_others=pusher_qs, max_depth=2)
        # planned on the fly, so gated here: a reaction that would come within MIN_CLEARANCE_M of the pusher
        # (at any q along its push) or within GATE_JOINT_MARGIN of a joint limit is not executed
        worst_c = min(x["min_clearance_m"] for x in clear_log[n_log:])
        worst_j = min(x["joint_limit_margin_rad"] for x in clear_log[n_log:])
        if worst_c < MIN_CLEARANCE_M or worst_j < GATE_JOINT_MARGIN:
            react.update(state="unsafe", t_commit=data.time, gate={"clearance_m": worst_c, "joint_margin_rad": worst_j})
            return
        qs = [q_now] + segs
        path = np.concatenate([franka_profile(a, b, react_speed, dt) for a, b in zip(qs[:-1], qs[1:])])
        stop = RollEstimator.predict(p, v, decel_used, 1e3)
        react.update(state="committed", t_commit=data.time, t_go=data.time + PLAN_DELAY, path=path, target=target,
                     pred=pred, stop_pred=stop, decel_measured=decel, decel_used=decel_used, v_commit=v.copy(),
                     p_commit=p.copy(), t_capture=t_cap, ball_still_at_commit=bool(ball_still),
                     t_arrive=data.time + PLAN_DELAY + len(path) * dt, truth_at_commit=data.xpos[bid].copy())
        for k, q1 in enumerate(segs):
            record(catcher, "catcher react", k, q1, react_speed, len(path))
        if rec:
            react["frame_commit"] = len(rec.frames)
        cam["draw"].update(target=target, pred=pred,
                           text=f"commit: v {np.linalg.norm(v):.2f} m/s, decel {decel:.2f} m/s2, arrive in {PLAN_DELAY + len(path) * dt:.2f} s")

    cam["hook"] = on_measurement
    t_push = data.time
    motion[pusher] = [push_path, 0]
    phase["label"] = "push"
    while data.time - t_push < MAX_WATCH + 6.0:
        tick()
        if react["state"] == "committed" and data.time >= react["t_go"] - 1e-9:
            motion[catcher] = [react["path"], 0]
            react["state"] = "moving"
            phase["label"] = "catcher reacts"
        if pusher not in motion and react["state"] == "watching":
            phase["label"] = "watching"
        if react["state"] == "moving" and catcher not in motion:
            react["state"] = "arrived"
            react["t_arrived"] = data.time
            phase["label"] = "catcher waits"
            if rec:
                react["frame_arrive"] = len(rec.frames)
        if react["state"] in ("arrived", "no block", "unsafe") and cam["est"].still() and cam["est"].travelled() > 0.03:
            break
    cam["hook"] = None
    b1 = data.xpos[bid].copy()
    pc = P.tcp(model, data, catcher)[0]
    edge_gap = float((pc - b1) @ u - r - pad_half)  # ball surface to the catcher's finger edge, along u
    lateral = float((b1 - pc) @ side)
    # was the ball still rolling when the fingers came down in front of it?
    t_stop_true = next((e["t"] for e in cam["log"] if e["t"] > t_push + 0.3 and
                        all(np.linalg.norm(np.array(x["truth"]) - b1) < 0.002 for x in cam["log"] if x["t"] >= e["t"])), None)
    result = {"reacted": react["state"] == "arrived", "react_state": react["state"], "ball_travel_mm": round(float((b1 - b0) @ u) * 1e3, 1),
              "ball_peak_speed_m_s": round(speed["ball"], 3), "ball_stop_to_fingers_mm": round(edge_gap * 1e3, 1),
              "ball_lateral_offset_mm": round(lateral * 1e3, 1)}
    if react["t_commit"] is not None:
        result["commit_after_push_start_s"] = round(react["t_commit"] - t_push, 3)
    if "v_commit" in react:
        result.update(
            commit_after_push_start_s=round(react["t_commit"] - t_push, 3),
            commit_after_motion_onset_s=round(react["t_commit"] - cam["est"].t_move, 3),
            hand_arrived_after_push_start_s=round(react.get("t_arrived", np.nan) - t_push, 3),
            ball_stopped_after_push_start_s=None if t_stop_true is None else round(t_stop_true - t_push, 3),
            ball_speed_seen_at_commit_m_s=round(float(np.linalg.norm(react["v_commit"])), 3),
            decel_measured_m_s2=round(react["decel_measured"], 3), decel_used_m_s2=round(react["decel_used"], 3),
            stop_predicted_vs_true_mm=round(float((react["stop_pred"] - b1) @ u) * 1e3, 1),
            target_ahead_of_ball_mm=round(edge_gap * 1e3, 1), ball_still_at_commit=react.get("ball_still_at_commit"),
            target_pulled_back_for_reach_mm=round(react.get("reach_short_m", 0.0) * 1e3))
        touch = speed.get("catch_touch")
        # caught rolling: the ball ran into the catcher's fingers while still moving (measured contact)
        result["caught_rolling"] = bool(touch is not None and touch[1] > 0.01)
        result["ball_speed_at_catcher_contact_m_s"] = None if touch is None else round(touch[1], 3)
    errs = [e["err_mm"] for e in cam["log"] if "err_mm" in e]
    result["tracker"] = {"frames": len(cam["log"]), "detected": len(errs),
                         "err_mm_median": round(float(np.median(errs)), 1) if errs else None,
                         "err_mm_max": round(float(np.max(errs)), 1) if errs else None,
                         "first_seen_err_mm": None if seen0 is None else round(float(np.linalg.norm(seen0 - b0)) * 1e3, 1)}
    # fingers that came down on or behind the ball (edge_gap < -1 cm) mean the prediction failed
    result["ok_to_pick"] = bool(react["state"] in ("no block", "unsafe") or (result["reacted"] and edge_gap > -0.01))
    if react.get("gate"):
        result["reaction_gated"] = react["gate"]

    # --- pusher out of the way, then the catcher picks the ball where the camera sees it
    go(pusher, P.tcp(model, data, pusher)[0] + [0, 0, HIGH], R_push, "pusher up", straight=True)
    go(pusher, P.tcp(model, data, pusher)[0] - u * PARK_BACK, R_push, "pusher park", straight=True)
    if result["ok_to_pick"]:
        recent = [np.array(e["p"]) for e in cam["log"][-10:] if "p" in e]
        seen = np.median(np.array(recent), 0) if recent else None
        if seen is not None:
            # the catcher must reach the grasp itself (pads over the ball): the left arm with its fingers across
            # the path reaches y >= ~-0.30 at ball height, so a ball that stops short is out of its reach
            q_reach, e_reach = P.ik(model, data, catcher, [seen[0], seen[1], z_block], R_catch,
                                    data.qpos[ids[catcher][0]].copy(), iters=600)
            lim = model.jnt_range[model.actuator_trnid[ids[catcher][2], 0]]
            m_reach = float(np.min(np.minimum(q_reach - lim[:, 0], lim[:, 1] - q_reach)))
            if e_reach > 1e-3 or m_reach < GATE_JOINT_MARGIN:
                result["pick_error"] = f"ball stopped out of the {catcher} arm's reach at {np.round(seen, 3).tolist()}"
                seen = None
        if seen is None:
            result["ok_to_pick"] = False
        else:
            result["pick_target_err_mm"] = round(float(np.linalg.norm(seen - data.xpos[bid])) * 1e3, 1)
            prepick = seen + u * (r + pad_half + BLOCK_MARGIN)
            prepick[2] = z_block
            pc = P.tcp(model, data, catcher)[0]
            if (pc - seen) @ u < r + pad_half or pc[2] > z_block + 0.02:  # not down in front of the ball yet
                go(catcher, [prepick[0], prepick[1], max(pc[2], ready[2])], R_catch, "catcher to ball")
                go(catcher, prepick, R_catch, "catcher down", straight=True)
            z_open = P.tcp(model, data, catcher)[0][2]
            gripper(catcher, OPEN_GAP_MM, "catcher open")
            # the pads ride up an arc as the fingers open and come back down as they close on the ball: set the
            # open height so the pads end GRASP_BELOW under the equator when they reach the ball's width
            rise = _pad_rise(model, data, catcher, gact[catcher], bid, 2 * r)
            pc = P.tcp(model, data, catcher)[0]
            z_grasp = max(seen[2] - GRASP_BELOW + rise, desk + FINGER_CLEARANCE
                          + (pc[2] - P.lowest_gripper_point(model, data, catcher)))
            result.update(open_pad_rise_mm=round((pc[2] - z_open) * 1e3, 1), close_to_ball_drop_mm=round(rise * 1e3, 1))
            go(catcher, [pc[0], pc[1], z_grasp], R_catch, "catcher lower", straight=True)
            pc = P.tcp(model, data, catcher)[0]
            go(catcher, pc + side * ((seen - pc) @ side), R_catch, "catcher align", straight=True)
            go(catcher, [seen[0], seen[1], z_grasp], R_catch, "catcher slide over", straight=True)
            gripper(catcher, None, "catcher grasp", seconds=1.5)
            gap = float(np.linalg.norm(P.tcp(model, data, catcher)[2])) * 1e3
            pad_z0, ball_z0 = P.tcp(model, data, catcher)[0][2], data.xpos[bid][2]
            cam["on"] = False
            go(catcher, P.tcp(model, data, catcher)[0] + [0, 0, LIFT], R_catch, "catcher lift", straight=True)
            step(1.0, label="hold")
            b2 = data.xpos[bid].copy()
            slip = (P.tcp(model, data, catcher)[0][2] - pad_z0) - (b2[2] - ball_z0)
            result.update(picked=bool(b2[2] - b1[2] > 0.8 * LIFT), lifted_mm=round(float(b2[2] - b1[2]) * 1e3, 1),
                          slip_in_grasp_mm=round(float(slip) * 1e3, 1), grasp_pad_distance_mm=round(gap, 1))
    result.update(min_clearance_m=round(min(x["min_clearance_m"] for x in clear_log), 4),
                  min_joint_limit_margin_rad=round(min(x["joint_limit_margin_rad"] for x in clear_log), 3),
                  unexpected_contacts_mm=bad_contacts, clearance=clear_log, plan=plan, camera_log=cam["log"],
                  push_speed=push_speed, react_speed=react_speed, cam_noise=cam_noise, cam_latency=cam_latency,
                  catcher_yaw_rad=yaw_used.get(catcher),
                  catcher_fingertip_drop_mm=round(drop_c * 1e3, 1), pusher_fingertip_drop_mm=round(drop_p * 1e3, 1),
                  sim_seconds=round(float(data.time), 2))
    result["plan_ok"] = bool(result.get("picked") and not bad_contacts and result["min_clearance_m"] >= MIN_CLEARANCE_M
                             and result["min_joint_limit_margin_rad"] >= GATE_JOINT_MARGIN)
    if rec and video:
        video.parent.mkdir(parents=True, exist_ok=True)
        rec.write(video)
        import cv2
        idx = {"start": 0, "commit": react.get("frame_commit"), "arrive": react.get("frame_arrive"), "end": -1}
        for k, i in idx.items():
            if i is None:
                continue
            i = min(i, len(rec.frames) - 1)
            cv2.imwrite(str(video.with_name(f"{video.stem}_{k}.png")), rec.frames[i][:, :, ::-1])
        result["video"] = str(video)
    return result


def _arm_of(model, b):
    while b > 0:
        n = model.body(b).name
        for a in ("left", "right"):
            if n.startswith((f"robot{a}_", f"gripper{a}_", f"{a}_d405", f"{a}_wrist")):
                return a
        b = model.body_parentid[b]
    return ""


def _pad_rise(model, data, arm, act, bid, width) -> float:
    """How far the pad centres drop between the fully open gripper and the pads touching an object `width`
    wide, measured on a copy of the sim with the ball moved out of the way (nothing else changes)."""
    d = mujoco.MjData(model)
    d.qpos[:], d.qvel[:], d.ctrl[:], d.act[:] = data.qpos, 0, data.ctrl, data.act
    j = model.body_jntadr[bid]
    d.qpos[model.jnt_qposadr[j] + 2] += 1.0
    mujoco.mj_forward(model, d)
    z0 = P.tcp(model, d, arm)[0][2]
    pads = P._pad_geoms(model, arm, "left"), P._pad_geoms(model, arm, "right")
    d.ctrl[act] = 255.0
    for _ in range(int(2.0 / model.opt.timestep)):
        mujoco.mj_step(model, d)
        fl, fr = (d.geom_xpos[g[0]] for g in pads)
        # inner faces: pad centre distance minus the two pads' thickness (smallest half size, each side)
        th = float(np.min(model.geom_size[pads[0][0]]) + np.min(model.geom_size[pads[1][0]]))
        if np.linalg.norm(fl - fr) - th <= width:
            return float(z0 - P.tcp(model, d, arm)[0][2])
    raise RuntimeError("gripper closed without reaching the ball width")


def _under(model, b, root) -> bool:
    while b > 0:
        if b == root:
            return True
        b = model.body_parentid[b]
    return False


def _desk_top(model, data) -> float:
    import scene
    pl = scene.load_table_plane()
    return float(pl["point_world"][2]) if pl else 0.056


def _support_top(model, data, bid, b0) -> float:
    """Highest top of non-ball props geoms within 6 cm (xy) of the ball: what the fingertips must clear."""
    top = _desk_top(model, data)
    for g in range(model.ngeom):
        bb = model.geom_bodyid[g]
        if bb == bid or not model.body(bb).name.startswith("props_") or not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        if model.body(bb).name.endswith(("desk", "worktop", "table")):
            continue
        if np.linalg.norm(data.geom_xpos[g][:2] - b0[:2]) < 0.06 + model.geom_rbound[g]:
            c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
            R = data.geom_xmat[g].reshape(3, 3)
            top = max(top, float(data.geom_xpos[g][2] + R[2] @ c + np.abs(R[2]) @ h))
    return top


def _face_offset(model, data, arm, u, band) -> float:
    """How far the closed gripper's collision geoms reach beyond the pad centre along u (the pushing face),
    counting only geoms that reach into the height band [pad z - band, pad z + band] (where the ball is)."""
    p = P.tcp(model, data, arm)[0]
    best = 0.0
    for g in P._gripper_geoms(model, arm):
        c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        R = data.geom_xmat[g].reshape(3, 3)
        cw = data.geom_xpos[g] + R @ c
        hz = np.abs(R[2]) @ h
        if cw[2] - hz > p[2] + band or cw[2] + hz < p[2] - band:
            continue
        best = max(best, float((cw - p) @ u + np.abs(R.T @ u) @ h))
    return best


SWEEP = {
    "nominal": [{}],
    "mu_roll": [{"mu_roll": v} for v in (0.0002, 0.001, 0.002, 0.004)],
    "mu_slide": [{"mu_slide": v} for v in (0.3, 1.0)],
    "bounce_damping": [{"bounce_damping": v} for v in (0.2, 0.5)],
    "push_speed": [{"push_speed": v} for v in (0.1, 0.15)],
    "world_gravity": [{"level_desk": False}],

    "react_speed": [{"react_speed": v} for v in (0.1, 0.3, 0.5)],  # > 0.2: sim only, above the real-run cap
    "cam_noise": [{"cam_noise": v} for v in (0.0, 0.008)],
    "cam_latency": [{"cam_latency": 0.15}],
    "seed": [{"seed": v} for v in (1, 2)],
    "ready_ahead": [{"ready_ahead": v} for v in (0.12, 0.15)],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("props", type=Path)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--ball", default="baseball")
    ap.add_argument("--push-speed", type=float, default=0.2, help="pusher speed factor for the push (<= 0.2)")
    ap.add_argument("--react-speed", type=float, default=REACT_SPEED, help="catcher reaction speed factor (<= 0.2)")
    ap.add_argument("--ready-ahead", type=float, default=READY_AHEAD)
    ap.add_argument("--mu-roll", type=float, default=0.0005,
                    help="ball and desk rolling friction [m] (sweep variants override it)")
    ap.add_argument("--world-gravity", action="store_true", help="gravity along world -z (desk sloped 1.3 deg)")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--only", nargs="+", help="with --sweep: only these groups (nominal always runs)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    assert 0 < a.push_speed <= 0.2 and 0 < a.react_speed <= 0.2
    meta = json.loads((a.inputs / "meta.json").read_text())
    out = a.out or (a.props.parent / "nudge")
    out.mkdir(parents=True, exist_ok=True)
    groups = SWEEP if a.sweep else {"nominal": [{}]}
    if a.only:
        groups = {k: v for k, v in groups.items() if k == "nominal" or k in a.only}
    allres = {}
    for gname, variants in groups.items():
        for params in variants:
            phys = {"mu_roll": a.mu_roll, "level_desk": not a.world_gravity}
            run_keys = ("push_speed", "react_speed", "ready_ahead", "cam_noise", "cam_latency", "seed")
            phys.update({k: v for k, v in params.items() if k not in run_keys})
            model, data, ball = build(a.props, meta, a.ball, phys)
            key = gname if not params else f"{gname}={list(params.values())[0]}"
            try:
                r = run(model, data, ball, push_speed=params.get("push_speed", a.push_speed),
                    react_speed=params.get("react_speed", a.react_speed), ready_ahead=params.get("ready_ahead", a.ready_ahead),
                    cam_noise=params.get("cam_noise", CAM_NOISE), cam_latency=params.get("cam_latency", CAM_LATENCY),
                    seed=params.get("seed", 0),
                    video=(out / "nudge.mp4") if gname == "nominal" else None)
            except Exception as ex:  # one variant failing should not end the sweep
                print(f"{key:22s} FAILED: {type(ex).__name__}: {ex}", flush=True)
                allres[key] = {"error": f"{type(ex).__name__}: {ex}", "params": params}
                continue
            r["params"] = params
            allres[key] = r
            print(f"{key:22s} rolling-catch={r.get('caught_rolling')} picked={r.get('picked')} "
                  f"travel {r['ball_travel_mm']} mm, commit +{r.get('commit_after_push_start_s')} s, arrive "
                  f"+{r.get('hand_arrived_after_push_start_s')} s, ball stops +{r.get('ball_stopped_after_push_start_s')} s, "
                  f"stop pred err {r.get('stop_predicted_vs_true_mm')} mm, ball-to-fingers {r['ball_stop_to_fingers_mm']} mm, "
                  f"tracker {r['tracker']['err_mm_median']}/{r['tracker']['err_mm_max']} mm, "
                  f"clearance {r['min_clearance_m'] * 100:.1f} cm, contacts {list(r['unexpected_contacts_mm'])[:3]}", flush=True)
    nominal = allres["nominal"]
    nominal.update(props=str(a.props.resolve()), inputs=str(a.inputs.resolve()), ball=a.ball,
                   stamp=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "nudge.json").write_text(json.dumps(nominal, indent=1))
    if a.sweep:
        (out / "nudge_sweep.json").write_text(json.dumps({k: {kk: v for kk, v in r.items() if kk not in ("plan", "clearance", "camera_log")}
                                                         for k, r in allres.items()}, indent=1))


if __name__ == "__main__":
    main()
