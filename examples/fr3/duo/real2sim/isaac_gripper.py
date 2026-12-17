"""The real Robotiq 2F-85's timing on e2erl's Isaac (Newton) gripper.

e2erl drives gripper{side}_left_driver_joint with an implicit PD (kp 17, kd 5, 60 N m) and sets the close
target in one step, so its pads move ~30 ms sooner and reach a 70 mm ball ~40 ms sooner than the real gripper.
IsaacRobotiqProfile puts the same motion model as the MuJoCo side (task_scene.RobotiqProfile: dead time, then
a velocity / acceleration limited ramp of the pad gap, measured on the real gripper at speed 150) in front of
that PD: the ramp's gap is mapped to a driver angle via a table measured in Isaac, with the ramp's velocity as
the velocity target. e2erl's code is not changed.

    # e2erl python, PYTHONPATH=~/e2erl, OMNI_KIT_ACCEPT_EULA=YES
    python isaac_gripper.py --step table   # driver angle -> pad gap, free space -> isaac_gripper_table.json
    python isaac_gripper.py --step fit     # real close / open commands, free space, vs the measured traces
    # rcs python
    python isaac_gripper.py --step mujoco_fit   # the same scoring of the MuJoCo gripper (task_scene)

    prof = IsaacRobotiqProfile(robot, "right", dt, close_angle)   # after sim.reset(); close_angle: e2erl's
    prof.command(None) / prof.command(70.0) / prof.command("open")
    ... every env step, before scene.write_data_to_sim(): prof.apply()

Pad gap: distance between the two pad box centres (pad1/pad2 mean) minus the pads' 4 mm, as the MuJoCo side.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TABLE_FP = HERE / "isaac_gripper_table.json"
TRACES_FP = HERE / "runs/measurements/gripper_traces_left_20261216.json"
OUT = HERE / "runs/measurements/isaac_gripper_fit"
# measured on the real gripper at speed 150 (task_scene.RobotiqProfile; repeated so Kit never loads mujoco)
DEAD_S = {"close": 0.016, "open": 0.024}
V = {"close": 156.0, "open": 128.0}  # mm/s pad gap
A = {"close": 4100.0, "open": 3000.0}  # mm/s^2
OPEN_GAP_MM = 85.0
PAD_BOX_IN_PAD_BODY = np.array([0.04326, 0.0, 0.12937])  # mean of pad1/pad2 in the pad body frame (RCS MJCF)
PAD_THICKNESS = 0.004  # both pads' half widths (2 mm each)
DRIVER_RANGE = (0.0, 0.8247423)  # e2erl ROBOTIQ_2F85_COMMAND_JOINT_POS_RANGE (open, ctrl 255)
# velocity-target gain: the driver's kd x (gain - 1) x v supplies the passive linkage drives' damping (e2erl
# gripper_passive, 0.5 on five joints), which otherwise holds the driver to ~1.2 rad/s. Fitted by --step fit
# (gains 1-3 x position leads 0-0.1 s; no lead fits best): pad-gap RMS 1.37 mm closing, 1.64 mm opening
VEL_GAIN = {"close": 1.4, "open": 1.5}
FIT_ARM = "left"  # the traces are the left gripper's
SWEEP = [{"close": c, "open": o} for c, o in ((1.0, 1.0), (1.3, 1.3), (1.35, 1.45), (1.4, 1.5), (1.45, 1.55))]


class GapRamp:
    """The real gripper's pad-gap reference: dead time, then accelerate to V, decelerate onto the goal.
    Integrated at 1 ms (as the MuJoCo side), however long the caller's step."""

    def __init__(self, gap_mm: float):
        self.ref, self.vel, self.goal, self.pending, self.t = gap_mm, 0.0, gap_mm, [], 0.0

    def command(self, t: float, goal_mm: float):
        k = "close" if goal_mm < self.ref else "open"
        self.pending.append((t + DEAD_S[k], goal_mm))

    def advance(self, t_end: float):
        while self.t < t_end - 1e-9:
            h = min(1e-3, t_end - self.t)
            self.t += h
            while self.pending and self.pending[0][0] <= self.t + 1e-9:
                self.goal = self.pending.pop(0)[1]
            e = self.goal - self.ref
            if abs(e) < 1e-6 and abs(self.vel) < 1e-6:
                continue
            k = "close" if e < 0 else "open"
            v_stop = np.sign(e) * min(V[k], np.sqrt(2 * A[k] * abs(e)))
            self.vel += np.clip(v_stop - self.vel, -A[k] * h, A[k] * h)
            step = self.vel * h
            if abs(step) >= abs(e):
                self.ref, self.vel = self.goal, 0.0
            else:
                self.ref += step
        return self.ref, self.vel


def load_table() -> tuple[np.ndarray, np.ndarray]:
    tab = json.loads(TABLE_FP.read_text())
    ang, gap = np.array(tab["driver_angle_rad"]), np.array(tab["pad_gap_mm"])
    return ang, gap


def gap_to_angle(gap_mm: float, ang: np.ndarray, gap: np.ndarray) -> float:
    o = np.argsort(gap)
    return float(np.interp(gap_mm, gap[o], ang[o]))


class IsaacRobotiqProfile:
    def __init__(self, robot, arm: str, dt: float, close_angle: float = DRIVER_RANGE[1],
                 vel_gain: dict | None = None):
        import torch

        self.torch, self.robot, self.dt = torch, robot, dt
        self.jid = [robot.joint_names.index(f"gripper{arm}_left_driver_joint")]
        self.ang, self.gap = load_table()
        self.close_angle = close_angle
        self.vel_gain = VEL_GAIN if vel_gain is None else vel_gain
        q = float(self._t(robot.data.joint_pos)[0, self.jid[0]])
        o = np.argsort(self.ang)
        self.ramp = GapRamp(float(np.interp(q, self.ang[o], self.gap[o])))
        self.t = 0.0

    def _t(self, a):
        return a.torch if hasattr(a, "torch") else a

    def command(self, gap_mm):
        """gap_mm: target pad gap in mm; None = close (grasp); "open" = fully open."""
        g = OPEN_GAP_MM if gap_mm == "open" else 0.0 if gap_mm is None else float(gap_mm)
        self.ramp.command(self.t, g)

    def apply(self):
        """Set the driver's position + velocity target for the end of the coming step."""
        self.t += self.dt
        r, v = self.ramp.advance(self.t)
        # the closed end is e2erl's own close target, so the final squeeze (grip torque) is unchanged
        a = min(gap_to_angle(r, self.ang, self.gap), self.close_angle)
        da = 0.0 if a >= self.close_angle else gap_to_angle(r + 0.5, self.ang, self.gap) - gap_to_angle(r - 0.5, self.ang, self.gap)
        dev = self._t(self.robot.data.joint_pos).device
        self.robot.set_joint_position_target_index(target=self.torch.tensor([[a]], dtype=self.torch.float32, device=dev), joint_ids=self.jid)
        self.robot.set_joint_velocity_target_index(
            target=self.torch.tensor([[self.vel_gain["close" if v < 0 else "open"] * da * v]], dtype=self.torch.float32, device=dev), joint_ids=self.jid
        )


# ------------------------------------------------------------------ Isaac scene (robot only)
def _isaac(arm: str):
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, device="cuda:0").app
    import isaaclab.sim as sim_utils
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.utils import configclass
    from scipy.spatial.transform import Rotation
    from e2erl.envs.isaac.robot.fr3_duo import FR3_DUO_ARTICULATION
    from e2erl.envs.isaac.task.base_env_cfg import BaseEnvCfg

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        robot = FR3_DUO_ARTICULATION.replace(prim_path="{ENV_REGEX_NS}/Robot")

    sim = sim_utils.SimulationContext(BaseEnvCfg().sim)
    scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=0.0))
    sim.reset()
    robot = scene["robot"]
    dt = sim.get_physics_dt()
    bn = robot.body_names
    pad_b = [bn.index(f"gripper{arm}_left_pad"), bn.index(f"gripper{arm}_right_pad")]

    def t_(a):
        return a.torch if hasattr(a, "torch") else a

    def gap_mm() -> float:
        p = t_(robot.data.body_link_pose_w)[0, pad_b].cpu().numpy()
        c = [x[:3] + Rotation.from_quat(x[3:7]).apply(PAD_BOX_IN_PAD_BODY) for x in p]
        return float((np.linalg.norm(c[0] - c[1]) - PAD_THICKNESS) * 1e3)

    def step():
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt)

    return app, robot, dt, gap_mm, step


def isaac_table():
    import torch

    app, robot, dt, gap_mm, step = _isaac(FIT_ARM)
    jid = [robot.joint_names.index(f"gripper{FIT_ARM}_left_driver_joint")]
    dev = robot.data.joint_pos.torch.device if hasattr(robot.data.joint_pos, "torch") else robot.data.joint_pos.device
    rows = []
    for a in np.linspace(*DRIVER_RANGE, 34):
        robot.set_joint_position_target_index(target=torch.tensor([[a]], dtype=torch.float32, device=dev), joint_ids=jid)
        for _ in range(40):
            step()
        q = float((robot.data.joint_pos.torch if hasattr(robot.data.joint_pos, "torch") else robot.data.joint_pos)[0, jid[0]])
        rows.append((float(a), q, gap_mm()))
    rows = np.array(rows)
    # keep the monotone part: once the fingers touch, the gap stops shrinking while the target runs on
    g = rows[:, 2]
    keep = np.concatenate([[True], np.diff(g) < -0.05])
    keep = np.logical_and.accumulate(keep)
    tab = {"driver_angle_rad": rows[keep, 1].round(5).tolist(), "pad_gap_mm": g[keep].round(3).tolist(),
           "target_rad_all": rows[:, 0].round(5).tolist(), "settled_rad_all": rows[:, 1].round(5).tolist(),
           "pad_gap_mm_all": g.round(3).tolist(), "arm": FIT_ARM, "dt": dt,
           "note": "free space, 0.4 s settle per target; driver_angle_rad / pad_gap_mm is the monotone part"}
    TABLE_FP.write_text(json.dumps(tab, indent=1))
    print(f"table: {keep.sum()} of {len(rows)} points, gap {g[keep].max():.1f} -> {g[keep].min():.1f} mm, "
          f"angle {rows[keep, 1].min():.3f} -> {rows[keep, 1].max():.3f} rad; fingers touch past "
          f"{rows[keep, 0].max():.3f} rad")
    app.close()


def _run_isaac_traces(ctx, profiled: bool, vel_gain: dict | None = None) -> dict:
    """Close from open and open from closed, 1.2 s each, pad gap every step. profiled=False: e2erl's own
    one-step targets (close 0.785 rad, open 0)."""
    import torch

    from grasp_compare import E2ERL_CLOSE

    robot, dt, gap_mm, step = ctx
    jid = [robot.joint_names.index(f"gripper{FIT_ARM}_left_driver_joint")]
    dev = robot.data.joint_pos.torch.device if hasattr(robot.data.joint_pos, "torch") else robot.data.joint_pos.device
    res = {}
    for move, start, goal in (("close", 0.0, None), ("open", E2ERL_CLOSE, "open")):
        robot.set_joint_position_target_index(target=torch.tensor([[start]], dtype=torch.float32, device=dev), joint_ids=jid)
        robot.set_joint_velocity_target_index(target=torch.zeros(1, 1, device=dev), joint_ids=jid)
        for _ in range(100):
            step()
        prof = IsaacRobotiqProfile(robot, FIT_ARM, dt, close_angle=E2ERL_CLOSE,
                                    vel_gain=vel_gain) if profiled else None
        if prof:
            prof.command(goal)
        else:
            robot.set_joint_position_target_index(
                target=torch.tensor([[E2ERL_CLOSE if goal is None else 0.0]], dtype=torch.float32, device=dev), joint_ids=jid)
        tr = [(0.0, gap_mm())]
        for k in range(120):
            if prof:
                prof.apply()
            step()
            tr.append(((k + 1) * dt * 1e3, gap_mm()))
        res[move] = tr
    return res


def _cross_ms(tr, thr: float, closing: bool) -> float:
    """First time the gap passes thr, linearly interpolated between samples."""
    tr = np.asarray(tr, float)
    hit = tr[:, 1] <= thr if closing else tr[:, 1] >= thr
    i = int(np.argmax(hit))
    if not hit[i]:
        return float("nan")
    if i == 0:
        return float(tr[0, 0])
    (t0, g0), (t1, g1) = tr[i - 1], tr[i]
    return float(t0 + (thr - g0) * (t1 - t0) / (g1 - g0))


def score(sim: dict, label: str, until_real_stop: bool = True) -> dict:
    """RMS / bias of the sim gap against every real sample (speed 150), sim interpolated at the real times."""
    real = json.loads(TRACES_FP.read_text())
    out = {}
    for move in ("close", "open"):
        s = np.array(sim[move])
        errs = []
        for rep in real[f"{move}_150"]:
            r = np.array(rep)
            r = r[r[:, 0] <= s[-1, 0]]
            if until_real_stop:  # the motion only: e2erl's close target stops ~4.5 mm, the real one ~1 mm
                end = r[-1, 1]
                r = r[: int(np.nonzero(np.abs(r[:, 1] - end) > 1.0)[0][-1]) + 2]
            errs.append(np.interp(r[:, 0], s[:, 0], s[:, 1]) - r[:, 1])
        e = np.concatenate(errs)
        # timing: when the gap crosses the baseball width closing / 15 mm opening, sim vs the real mean
        thr = 70.65 if move == "close" else 15.0
        t_real = float(np.mean([_cross_ms(rep, thr, move == "close") for rep in real[f"{move}_150"]]))
        out[move] = dict(rms_mm=round(float(np.sqrt(np.mean(e**2))), 2), bias_mm=round(float(e.mean()), 2),
                         max_abs_mm=round(float(np.abs(e).max()), 2),
                         t_cross_ms=round(_cross_ms(s, thr, move == "close"), 1), t_cross_real_ms=round(t_real, 1), cross_mm=thr)
    print(f"{label:22s} " + "  ".join(
        f"{m}: RMS {r['rms_mm']} mm (bias {r['bias_mm']:+}, max {r['max_abs_mm']}), "
        f"{r['cross_mm']} mm at {r['t_cross_ms']} ms (real {r['t_cross_real_ms']})" for m, r in out.items()))
    return out


def isaac_fit():
    OUT.mkdir(parents=True, exist_ok=True)
    app, *ctx = _isaac(FIT_ARM)
    sims = {"isaac_e2erl_one_step": _run_isaac_traces(ctx, profiled=False)}
    for g in SWEEP:
        sims[f"isaac_robotiq_vgain_{g['close']:.2f}_{g['open']:.2f}"] = _run_isaac_traces(ctx, True, vel_gain=g)
    rep = {k: score(v, k, until_real_stop=True) for k, v in sims.items()}
    (OUT / "isaac_fit.json").write_text(json.dumps(dict(report=rep, traces=sims), indent=1))
    app.close()


def mujoco_fit():
    """The MuJoCo side (task_scene.RobotiqProfile through the RCS gripper), scored the same way."""
    import mujoco

    import pick_sim as P
    from task_scene import RobotiqProfile, build

    OUT.mkdir(parents=True, exist_ok=True)
    inputs = HERE / "runs/astra-zeroshot-v6/inputs"
    meta = json.loads((inputs / "meta.json").read_text())
    m, d, bname = build(HERE / "runs/astra-zeroshot-v6/physics_compare_out/ball_scene.xml", meta, "baseball", {})
    j = m.body_jntadr[m.body(bname).id]
    d.qpos[m.jnt_qposadr[j] + 2] += 1.0  # ball out of the way
    away = d.qpos[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 7].copy()
    ids = P._arm_ids(m, FIT_ARM)
    act = m.actuator(f"gripper{FIT_ARM}_fingers_actuator").id
    gl, gr = P._pad_geoms(m, FIT_ARM, "left"), P._pad_geoms(m, FIT_ARM, "right")
    hold = d.qpos[ids[0]].copy()
    d.ctrl[ids[2]] = hold

    def gap():
        return float((np.linalg.norm(d.geom_xpos[gl].mean(0) - d.geom_xpos[gr].mean(0)) - PAD_THICKNESS) * 1e3)

    def run(n):
        for _ in range(n):
            d.qpos[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 7] = away
            d.qvel[m.jnt_dofadr[j]:m.jnt_dofadr[j] + 6] = 0
            prof.apply()
            mujoco.mj_step(m, d)

    sim = {}
    prof = RobotiqProfile(m, d, {FIT_ARM: act})
    for move, start, goal in (("close", "open", None), ("open", None, "open")):
        prof.command(FIT_ARM, start)
        run(1500)
        prof.command(FIT_ARM, goal)
        tr, sub = [(0.0, gap())], int(round(0.01 / m.opt.timestep))
        for k in range(120):
            run(sub)
            tr.append(((k + 1) * 10.0, gap()))
        sim[move] = tr
    rep = {"mujoco_robotiq_profile": score(sim, "mujoco_robotiq_profile", until_real_stop=True)}
    (OUT / "mujoco_fit.json").write_text(json.dumps(dict(report=rep, traces=sim), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["table", "fit", "mujoco_fit"], required=True)
    a = ap.parse_args()
    {"table": isaac_table, "fit": isaac_fit, "mujoco_fit": mujoco_fit}[a.step]()


if __name__ == "__main__":
    main()
