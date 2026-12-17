"""Grasp physics in MuJoCo vs Isaac (e2erl: Isaac Lab 3 + Newton) on the same desk + ball (physics_compare.py's
ball_scene.xml and its USD): the right arm follows one precomputed joint path in both (kinematically, so the arm
controllers cannot differ), and only the gripper and contacts react.

    python grasp_compare.py runs/<run>/props.xml --inputs runs/<run>/inputs --scene <physics_compare_out>

Path (fingers down, closing axis along world x): above the ball -> pads at the ball's equator -> close ->
lift 10 cm -> shake +-5 cm along y at up to ~0.3 m/s -> hold 1 s. Gravity normal to the desk in all variants.

Variants:
  mujoco_ours         policy_env's physics: RCS Robotiq, pads condim 6 / solref 2 ms / rolling (task_scene),
                      the real Robotiq's timing (RobotiqProfile), 50 N
  mujoco_e2erl_pads   the same with the gripper model's own pads (condim 3, priority 1) and e2erl's 8 ms solref
  isaac_e2erl         e2erl's FR3 duo as shipped: pads solref 8 ms, driver-joint PD (kp 17, kd 5, 60 N m) to the
                      close target 0.785 rad in one step
  isaac_ourpads       the same with the pads at condim 6, solref 2 ms (as mujoco_ours)
  isaac_robotiq       isaac_e2erl with the real Robotiq's timing in front of e2erl's driver PD (isaac_gripper.py)
  isaac_e2erl_armgains  isaac_e2erl with e2erl's own (soft) arm joint gains; the others use the RCS MuJoCo arm
                      servo gains so both backends move the hand alike
Both arms track the plan on their joint position drives (never teleported: that pumps energy into the grasp).
Metrics: pad centre agreement at the grasp pose (geometry), contact time after the close command, held at the
end, ball lift vs hand lift, ball motion relative to the pad centre during lift + shake.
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
ARM = os.environ.get("GRASP_ARM", "right")
OTHER = "left" if ARM == "right" else "right"
PAD_BOX_IN_PAD_BODY = np.array([0.04326, 0.0, 0.12937])  # mean of pad1/pad2 in the pad body frame (RCS 2F-85 MJCF)
GRASP_BELOW = float(os.environ.get("GRASP_BELOW", 0.003))  # as nudge_catch_sim: pads close this far below the equator
FINGER_CLEARANCE = 0.004
CLOSE_ALONG = os.environ.get("GRASP_CLOSE_ALONG", "x")  # world axis of the closing direction
DT = 0.01  # path sample period (= one Isaac env step: 100 Hz x 4 substeps)
E2ERL_CLOSE = 0.8247423 + 0.0477049 * (0.0 - 0.8247423)  # e2erl BinaryJointPositionAction close target [rad]


def _minjerk(s):
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


# ------------------------------------------------------------------ plan (rcs python)
def plan(scene_xml: Path, inputs: Path, out: Path):
    sys.path.insert(0, str(HERE))
    import policy_env as E
    env = E.DuoPolicyEnv(scene_xml, inputs, cam_noise=0.0)
    env.reset()
    m, d = env.model, env.data
    info = env.info
    ball = d.xpos[env.bid].copy()
    n = np.asarray(info["table_plane"]["normal"], float)
    n /= np.linalg.norm(n)
    ax = np.asarray(info["arms"][ARM]["closing_axis_tcp"], float)  # closing axis in the TCP frame (~ -y)
    q0 = d.qpos[env.ids[ARM][0]].copy()
    best = None
    for sgn in (1, -1):
        z = -n
        e = np.array([1.0, 0, 0]) if CLOSE_ALONG == "x" else np.array([0, 1.0, 0])
        yw = e - n * (e @ n)
        yw = sgn * yw / np.linalg.norm(yw)
        # TCP frame with the closing axis along world x: closing axis (TCP) -> yw, TCP z -> -n
        Rt = np.column_stack([np.cross(yw, z), yw, z])  # if closing axis were +y_tcp
        if ax[1] < 0:
            Rt = np.column_stack([-Rt[:, 0], -Rt[:, 1], Rt[:, 2]])
        T = np.eye(4)
        T[:3, :3] = Rt
        T[:3, 3] = ball
        q, err = env.ik(ARM, T, q0)
        lo, hi = env.q_lim[ARM][:, 0], env.q_lim[ARM][:, 1]
        margin = float(np.min(np.minimum(q - lo, hi - q)))
        if err < 2e-3 and (best is None or margin > best[0]):
            best = (margin, Rt, q)
    if best is None:
        raise SystemExit("no IK solution for the grasp pose")
    margin, Rt, q_grasp = best
    # grasp height exactly as nudge_catch_sim (validated by its sim picks): the pads (pad-box mean = this TCP)
    # drop `rise` from the open gripper to the ball's width; close GRASP_BELOW under the equator, fingertips
    # >= FINGER_CLEARANCE above the desk
    import mujoco
    import pick_sim as P
    from task_scene import _pad_rise
    d2 = mujoco.MjData(m)
    d2.qpos[:], d2.ctrl[:] = d.qpos, d.ctrl
    d2.qpos[env.ids[ARM][0]] = q_grasp
    mujoco.mj_forward(m, d2)
    rise = _pad_rise(m, d2, ARM, env.gact[ARM], env.bid, 2 * float(info["objects"]["baseball"]["radius"]))
    pc = P.tcp(m, d2, ARM)[0]
    desk_z = float(info["table_plane"]["point"][2] + (np.asarray(info["table_plane"]["point"])[:2] - ball[:2]) @ n[:2] / n[2])
    z = max(ball[2] - GRASP_BELOW + rise, desk_z + FINGER_CLEARANCE + (pc[2] - P.lowest_gripper_point(m, d2, ARM)))
    tcp_at_grasp = np.array([ball[0], ball[1], z])
    q_grasp, _ = env.ik(ARM, np.block([[Rt, tcp_at_grasp[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]), q_grasp)
    shift = tcp_at_grasp - ball
    off_tcp = np.array([0, 0, rise])

    def pose(p):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = Rt, p
        return T

    # TCP waypoints [(duration s, position)], straight lines with a min-jerk profile
    above = tcp_at_grasp + 0.12 * n
    lift = tcp_at_grasp + 0.10 * n
    ball_tcp = tcp_at_grasp
    y = np.array([0.0, 1.0, 0.0]) - n * n[1]
    y /= np.linalg.norm(y)
    segs = [("descend", 2.0, above, ball_tcp), ("settle", 0.4, ball_tcp, ball_tcp), ("close", 1.2, ball_tcp, ball_tcp),
            ("lift", 1.0, ball_tcp, lift), ("shake+", 0.4, lift, lift + 0.05 * y), ("shake-", 0.6, lift + 0.05 * y, lift - 0.05 * y),
            ("shake+", 0.6, lift - 0.05 * y, lift + 0.05 * y), ("shake0", 0.4, lift + 0.05 * y, lift), ("hold", 1.0, lift, lift)]
    q_above, _ = env.ik(ARM, pose(above), q_grasp)
    # approach: joint-space min-jerk from the current q to above the ball
    qs, phases = [], []
    N = int(2.5 / DT)
    for k in range(N):
        qs.append(q0 + (q_above - q0) * _minjerk(k / (N - 1)))
        phases.append("approach")
    q = q_above
    for name, dur, a, b in segs:
        N = max(1, int(round(dur / DT)))
        for k in range(N):
            p = a + (b - a) * _minjerk((k + 1) / N)
            q, err = env.ik(ARM, pose(p), q)
            qs.append(q.copy())
            phases.append(name)
    t_close = DT * phases.index("close")
    qs = np.array(qs)
    vmax = float(np.max(np.abs(np.diff(qs, axis=0))) / DT)
    other = d.qpos[env.ids[OTHER][0]].copy()
    clr = min(env.clearance_q(other, qq) for qq in qs[::10])
    # pad centre at the grasp pose in the RCS model (for the geometry check)
    env.kd.qpos[:] = d.qpos
    env.kd.qpos[env.ids[ARM][0]] = q_grasp
    import mujoco
    mujoco.mj_kinematics(m, env.kd)
    pc = env.kd.geom_xpos[env.pads[ARM]].mean(0)
    print(f"pad drop to the ball's width {rise * 1e3:.1f} mm; open TCP {shift[2] * 1e3:.1f} mm above the ball centre")
    res = {"dt": DT, "q": qs.tolist(), "phase": phases, "t_close": t_close, "q_left": other.tolist(),
           "ball": ball.tolist(), "joint_margin": margin, "max_joint_speed": vmax, "min_clearance": clr,
           "pad_centre_at_grasp_rcs": pc.tolist(), "q_grasp": q_grasp.tolist()}
    (out / "grasp_plan.json").write_text(json.dumps(res))
    print(f"plan: {len(qs)} samples, close at {t_close:.2f} s, joint margin {margin:.2f} rad, max joint speed "
          f"{vmax:.2f} rad/s, min arm clearance {clr * 100:.1f} cm, open pad centre - ball {np.linalg.norm(pc - ball) * 1e3:.1f} mm")


# ------------------------------------------------------------------ MuJoCo
def run_mujoco(scene_xml: Path, inputs: Path, out: Path, variant: str):
    import mujoco
    sys.path.insert(0, str(HERE))
    import pick_sim as P
    from task_scene import RobotiqProfile, build
    pl = json.loads((out / "grasp_plan.json").read_text())
    meta = json.loads((inputs / "meta.json").read_text())
    # mujoco_e2erl_pads: the gripper model's own pad contact (condim 3, priority 1: no torsion / rolling at the
    # pads, whatever the ball has) with e2erl's 8 ms time constant
    params = {} if variant == "mujoco_ours" else {"pad_condim": 3, "pad_solref": 0.008}
    m, d, bname = build(scene_xml, meta, "baseball", params)
    pads = [g for s in ("left", "right") for g in P._pad_geoms(m, ARM, s)]
    ids = {a: P._arm_ids(m, a) for a in ("left", "right")}
    gact = {a: m.actuator(f"gripper{a}_fingers_actuator").id for a in ("left", "right")}
    bid = m.body(bname).id
    q = np.array(pl["q"])
    ql = np.array(pl["q_left"])
    sub = int(round(DT / m.opt.timestep))
    # start: arm at the first sample, gripper open, ball settled
    d.qpos[ids[ARM][0]] = q[0]
    d.qpos[ids[OTHER][0]] = ql
    mujoco.mj_forward(m, d)
    assert all((m.actuator_biastype[ids[a][2]] == 1).all() for a in ids), "arm actuators must be position servos"
    for a, qa in ((ARM, q[0]), (OTHER, ql)):
        d.ctrl[ids[a][2]] = qa
    grip = RobotiqProfile(m, d, {ARM: gact[ARM]})
    rec = []
    closed = False
    for k in range(len(q) - 1):
        if not closed and k * DT >= pl["t_close"]:
            grip.command(ARM, None)
            closed = True
        for j in range(sub):
            a = (j + 1) / sub
            # both arms on the model's joint position servos (kp 2000-4500; the model compensates gravity itself,
            # body_gravcomp + actgravcomp); teleporting
            # qpos every step instead lets the contact solver move the arm and then snaps it back, which pumps
            # energy into the grasp and squeezes the ball out
            for arm, qd in ((ARM, q[k] + (q[k + 1] - q[k]) * a), (OTHER, ql)):
                qa, va, ua = ids[arm]
                d.ctrl[ua] = qd
            grip.apply()
            mujoco.mj_step(m, d)
        force = 0.0
        for c in range(d.ncon):
            con = d.contact[c]
            if (con.geom1 in pads and m.geom_bodyid[con.geom2] == bid) or (con.geom2 in pads and m.geom_bodyid[con.geom1] == bid):
                f = np.zeros(6)
                mujoco.mj_contactForce(m, d, c, f)
                force += abs(f[0])
        rec.append([(k + 1) * DT, *d.xpos[bid], *d.geom_xpos[pads].mean(0), force])
    (out / f"{variant}.json").write_text(json.dumps({"trace": np.round(rec, 6).tolist()}))


# ------------------------------------------------------------------ Isaac
def run_isaac(props_usd: Path, inputs: Path, out: Path, variant: str):
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, device="cuda:0").app  # noqa: F841
    import isaaclab.sim as sim_utils
    import torch
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.utils import configclass
    from isaaclab_newton.sim.schemas import MujocoCollisionCfg
    from pxr import Gf, Sdf, Usd
    from scipy.spatial.transform import Rotation
    sys.path.insert(0, str(E2ERL))
    from e2erl.envs.isaac.robot.fr3_duo import FR3_DUO_ARTICULATION, FR3_DUO_ASSET_DIR, FR3_DUO_RIG_CALIBRATION
    from e2erl.envs.isaac.task.base_env_cfg import BaseEnvCfg

    pl = json.loads((out / "grasp_plan.json").read_text())
    meta = json.loads((inputs / "meta.json").read_text())
    tp = meta["table_plane"]
    n = np.asarray(tp["normal_world"], float)
    n /= np.linalg.norm(n)

    # calibrated right base, as isaac_check.py
    src_usd = FR3_DUO_ASSET_DIR / "robot/fr3_duo_robot.usdc"
    rb = FR3_DUO_RIG_CALIBRATION["robot_bases"]["robotright_base"]
    w, x, y, z = rb["quat"]
    ov_path = out / "fr3_duo_robot_calibrated.usda"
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
    actuators = dict(FR3_DUO_ARTICULATION.actuators)
    if variant != "isaac_e2erl_armgains":
        # the RCS MuJoCo arm servos' gains (kp 4500/3500/2000, kv = kp / 10), so both backends move the hand the
        # same way and the comparison isolates gripper + contact physics; e2erl's own arm gains are ~30x softer
        actuators["arm"] = actuators["arm"].replace(
            stiffness={".*joint[1-2]": 4500.0, ".*joint[3-4]": 3500.0, ".*joint[5-7]": 2000.0},
            damping={".*joint[1-2]": 450.0, ".*joint[3-4]": 350.0, ".*joint[5-7]": 200.0})
    if variant == "isaac_ourpads":
        spawn = spawn.replace(gripper_pad_collision=MujocoCollisionCfg(solref=(0.002, 1.0), condim=6))

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        robot = FR3_DUO_ARTICULATION.replace(prim_path="{ENV_REGEX_NS}/Robot", spawn=spawn, actuators=actuators)
        props = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Props", spawn=sim_utils.UsdFileCfg(usd_path=str(props_usd)),
                             init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(E2ERL_FROM_RCS.tolist())))
        ball = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Props/Geometry/baseball", spawn=None)

    sim_cfg = BaseEnvCfg().sim
    sim_cfg.gravity = tuple((-9.81 * n).tolist())
    sim = sim_utils.SimulationContext(sim_cfg)
    scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=0.0))
    sim.reset()
    robot, ball = scene["robot"], scene["ball"]
    dt = sim.get_physics_dt()
    assert abs(dt - DT) < 1e-9, dt

    def T(a):
        return a.torch if hasattr(a, "torch") else a

    names = robot.joint_names
    jid = {a: [names.index(f"robot{a}_fr3_joint{i}") for i in range(1, 8)] for a in ("left", "right")}
    g_driver = names.index(f"gripper{ARM}_left_driver_joint")
    dev = T(robot.data.joint_pos).device
    q = torch.tensor(pl["q"], dtype=torch.float32, device=dev)
    ql = torch.tensor(pl["q_left"], dtype=torch.float32, device=dev)
    full = T(robot.data.default_joint_pos).clone()
    full[0, jid[ARM]] = q[0]
    full[0, jid[OTHER]] = ql
    c_left = float(meta.get("gripper_closure", {}).get("left", 0.0))
    for k, nm in enumerate(names):
        if nm.startswith("gripperleft_"):
            full[0, k] = c_left * 0.8247423
        if nm.startswith(f"gripper{ARM}_"):
            full[0, k] = 0.0
    robot.write_joint_position_to_sim_index(position=full)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(full))
    robot.set_joint_position_target_index(target=full)
    scene.write_data_to_sim()
    for _ in range(50):  # settle (ball, gripper) with the arms held
        sim.step(render=False)
        scene.update(dt)
    bn = robot.body_names
    pad_b = [bn.index(f"gripper{ARM}_left_pad"), bn.index(f"gripper{ARM}_right_pad")]
    prof = None
    if variant == "isaac_robotiq":
        from isaac_gripper import IsaacRobotiqProfile
        prof = IsaacRobotiqProfile(robot, ARM, dt, close_angle=E2ERL_CLOSE)
    rec, closed = [], False
    pc_grasp = None
    max_err = 0.0
    for k in range(len(q) - 1):
        if not closed and k * DT >= pl["t_close"]:
            if prof:
                prof.command(None)
            else:
                robot.set_joint_position_target_index(target=torch.tensor([[E2ERL_CLOSE]], device=dev), joint_ids=[g_driver])
            closed = True
        if prof:
            prof.apply()
        # arms on e2erl's own joint PD drives (targets only, as the MuJoCo run: teleporting the joints every
        # step lets the contact solver move the arm and snaps it back, pumping energy into the grasp)
        for a, qa in ((ARM, q[k + 1][None]), (OTHER, ql[None])):
            robot.set_joint_position_target_index(target=qa, joint_ids=jid[a])
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt)
        bp = T(ball.data.root_link_pose_w)[0, :3].cpu().numpy() - E2ERL_FROM_RCS
        pose = T(robot.data.body_link_pose_w)[0, pad_b].cpu().numpy()
        # pad box centres: the RCS model's pad-geom offset in the pad body frame (same body frames in the USD)
        pads = np.array([p[:3] + Rotation.from_quat(p[3:7]).apply(PAD_BOX_IN_PAD_BODY) for p in pose]) - E2ERL_FROM_RCS
        tau = float(T(robot.data.applied_torque)[0, g_driver]) if hasattr(robot.data, "applied_torque") else float("nan")
        rec.append([(k + 1) * DT, *bp, *pads.mean(0), tau])
        terr = float((T(robot.data.joint_pos)[0, jid[ARM]] - q[k + 1]).abs().max())
        max_err = max(max_err, terr)
        if pc_grasp is None and k * DT >= pl["t_close"] - DT:
            pc_grasp = pads.mean(0).tolist()
    (out / f"{variant}.json").write_text(json.dumps({"trace": np.round(rec, 6).tolist(), "pad_centre_at_close": pc_grasp,
                                                     "note": "last column: driver joint applied torque [N m]",
                                                     "max_joint_tracking_err_rad": max_err}))
    app.close()


# ------------------------------------------------------------------ report
def metrics(out: Path, variant: str) -> dict:
    pl = json.loads((out / "grasp_plan.json").read_text())
    rec = json.loads((out / f"{variant}.json").read_text())
    tr = np.array(rec["trace"])
    t, b, pc, f = tr[:, 0], tr[:, 1:4], tr[:, 4:7], tr[:, 7]
    ph = np.array(pl["phase"][1:len(t) + 1])
    b0 = np.array(pl["ball"])
    ic = int(np.argmax(t >= pl["t_close"]))
    moved = np.nonzero(np.linalg.norm(b[ic:] - b[ic], axis=1) > 0.001)[0]
    il = int(np.nonzero(ph == "lift")[0][0])
    ish = np.nonzero(np.char.startswith(ph.astype(str), "shake"))[0]
    rel = b - pc
    r0 = rel[il - 1]
    dev = np.linalg.norm(rel - r0, axis=1)
    hand_lift = float((pc[-1] - pc[il - 1]) @ np.array([0, 0, 1.0]))
    ball_lift = float(b[-1, 2] - b[il - 1, 2])
    pc_g = np.array(pl["pad_centre_at_grasp_rcs"])
    pc_close = pc[ic - 1]
    out_m = {"pad_centre_vs_rcs_model_mm": round(float(np.linalg.norm(pc_close - pc_g)) * 1e3, 1),
             "ball_vs_pad_centre_before_close_mm": round(float(np.linalg.norm(b[ic - 1] - pc_close)) * 1e3, 1),
             "first_ball_motion_after_close_ms": round(float(t[ic + moved[0]] - t[ic]) * 1e3) if len(moved) else None,
             "held_at_end": bool(ball_lift > 0.05 and dev[-1] < 0.03),
             "ball_lift_mm": round(ball_lift * 1e3, 1), "hand_lift_mm": round(hand_lift * 1e3, 1),
             "slip_during_lift_mm": round(float(dev[ish[0] - 1]) * 1e3, 1) if len(ish) else None,
             "max_slip_during_shake_mm": round(float(dev[ish].max()) * 1e3, 1) if len(ish) else None,
             "slip_at_end_mm": round(float(dev[-1]) * 1e3, 1),
             "ball_drop_during_shake_mm": round(float((rel[ish[0] - 1, 2] - rel[ish, 2]).max()) * 1e3, 1) if len(ish) else None,
             "ball_offset_from_start_before_close_mm": round(float(np.linalg.norm(b[ic - 1, :2] - b0[:2])) * 1e3, 1)}
    if variant.startswith("mujoco"):
        out_m["grip_force_N_end"] = round(float(f[-1]), 1)
    else:
        out_m["driver_torque_Nm_end"] = round(float(f[-1]), 2)
    return out_m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("props", type=Path)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--scene", type=Path, required=True, help="physics_compare.py output (ball_scene.xml, isaac_usd/)")
    ap.add_argument("--out", type=Path, default=Path("grasp_compare_out"))
    ap.add_argument("--step", default="all")
    a = ap.parse_args()
    out, inputs, sc = a.out.resolve(), a.inputs.resolve(), a.scene.resolve()
    out.mkdir(parents=True, exist_ok=True)
    xml = sc / "ball_scene.xml"
    usd = sorted((sc / "isaac_usd" / "usd").glob("*.usd*"))[0] if (sc / "isaac_usd" / "usd").exists() else None
    me = str(Path(__file__).resolve())
    variants = ["mujoco_ours", "mujoco_e2erl_pads", "isaac_e2erl", "isaac_ourpads", "isaac_robotiq", "isaac_e2erl_armgains"]
    if a.step == "plan":
        plan(xml, inputs, out)
    elif a.step.startswith("mujoco"):
        run_mujoco(xml, inputs, out, a.step)
    elif a.step.startswith("isaac"):
        run_isaac(usd, inputs, out, a.step)
    elif a.step == "report":
        rep = {v: metrics(out, v) for v in variants if (out / f"{v}.json").exists()}
        (out / "report.json").write_text(json.dumps(rep, indent=1))
        for v, r in rep.items():
            print(f"{v:18s} {r}")
    else:
        envs = {"e2erl": dict(os.environ, PYTHONPATH=str(E2ERL), OMNI_KIT_ACCEPT_EULA="YES"), "rcs": dict(os.environ, MUJOCO_GL="egl")}
        common = [str(a.props), "--inputs", str(inputs), "--scene", str(sc), "--out", str(out)]
        for step in ["plan", "mujoco_ours", "mujoco_e2erl_pads"]:
            subprocess.run([str(RCS_PY), me, *common, "--step", step], check=True, env=envs["rcs"])
        for step in ["isaac_e2erl", "isaac_ourpads", "isaac_robotiq", "isaac_e2erl_armgains"]:
            subprocess.run([str(E2ERL_PY), me, *common, "--step", step], check=True, env=envs["e2erl"])
        subprocess.run([str(RCS_PY), me, *common, "--step", "report"], check=True, env=envs["rcs"])


if __name__ == "__main__":
    main()
