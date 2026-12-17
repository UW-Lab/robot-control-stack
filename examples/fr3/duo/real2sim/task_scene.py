"""The scene for real2sim manipulation tasks: an astra props.xml in the calibrated duo (scene.build), with the
physics fixes the ball tasks needed. Shared by the scripted baselines and the code-as-policy harness. No robot.

  build(props, meta, ball, params)   both grippers open; the ball's rolling friction (and the surfaces it rolls
                                     on), Robotiq pad contacts that hold a sphere, gravity normal to the desk
  gap_ctrl(mm)                       Robotiq actuator ctrl for a pad gap
  _pad_rise(...)                     pad-centre drop from fully open to touching an object of a given width
"""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np

import pick_sim as P

OPEN_GAP_MM = 85.0
PAD_SOLREF = 0.002  # [s] pad contact time constant, see build()
PAD_ROLL = 0.002  # [m] Robotiq pad rolling friction (contact patch), see build()


def gap_ctrl(gap_mm: float) -> float:
    """Robotiq actuator ctrl for a pad gap (sim_gripper's width map: linear in ctrl between 85 mm and 0)."""
    from sim_gripper import CTRL_CLOSED, CTRL_OPEN
    w = np.clip(gap_mm / OPEN_GAP_MM, 0, 1)
    return float(CTRL_CLOSED + (CTRL_OPEN - CTRL_CLOSED) * w)


def ctrl_gap(ctrl: float) -> float:
    """Inverse of gap_ctrl (ctrl 0, the open command, is ~87 mm)."""
    from sim_gripper import CTRL_CLOSED, CTRL_OPEN
    return OPEN_GAP_MM * (CTRL_CLOSED - ctrl) / (CTRL_CLOSED - CTRL_OPEN)


class RobotiqProfile:
    """The real Robotiq 2F-85's motion in front of the sim gripper's position servo (which alone snaps shut
    in ~30 ms). Measured on the left gripper at speed 150 (gripper_latency.py, runs/measurements/
    gripper_traces_left_20261216.json): the fingers start ~16-24 ms after the go_to() call (the USB-serial
    write alone is 16 ms), then accelerate to a steady rate of ~150 mm/s closing and ~130 mm/s opening, and decelerate onto the goal (velocity feed-forward cancels the servo's own lag). A new command re-plans from the current reference
    after the same dead time. "close" drives the reference to 0 (force builds to the 50 N cap about 6 mm past
    contact, as the real one ramps its grip after stalling).

        prof = RobotiqProfile(model, data, {"left": act_id, ...}); prof.command("left", 0.0 or gap_mm or None)
        ... before every mj_step: prof.apply()
    """
    # fitted to the traces through this sim gripper (pad-gap RMS 1.6 mm closing, 1.4 mm opening, no bias)
    DEAD_S = {"close": 0.016, "open": 0.024}  # from the go_to() call to the reference starting to move
    V = {"close": 156.0, "open": 128.0}       # mm/s pad gap at speed 150
    A = {"close": 4100.0, "open": 3000.0}     # mm/s^2

    def __init__(self, model, data, acts: dict):
        self.d, self.acts = data, acts
        self.ref = {a: ctrl_gap(float(data.ctrl[i])) for a, i in acts.items()}
        self.vel = {a: 0.0 for a in acts}
        self.goal = dict(self.ref)
        self.pending = {a: [] for a in acts}
        self.dt = float(model.opt.timestep)
        # the servo (kp, kv) trails a ramp by v * kv/kp: lead the reference by that much
        self.lead = {a: float(model.actuator_biasprm[i][2] / model.actuator_biasprm[i][1]) for a, i in acts.items()}

    def command(self, arm, gap_mm):
        """gap_mm: target pad gap in mm; 0 or None = close/grasp; 'open' = fully open."""
        g = ctrl_gap(0.0) if gap_mm == "open" else 0.0 if gap_mm is None else float(gap_mm)
        k = "close" if g < self.ref[arm] else "open"
        self.pending[arm].append((self.d.time + self.DEAD_S[k], g))

    def apply(self):
        t = self.d.time
        for a, i in self.acts.items():
            while self.pending[a] and self.pending[a][0][0] <= t + 1e-9:
                self.goal[a] = self.pending[a].pop(0)[1]
            e = self.goal[a] - self.ref[a]
            if abs(e) < 1e-6 and abs(self.vel[a]) < 1e-6:
                continue
            k = "close" if e < 0 else "open"
            vmax, acc = self.V[k], self.A[k]
            v_stop = np.sign(e) * min(vmax, np.sqrt(2 * acc * abs(e)))  # fastest speed that can still stop
            dv = np.clip(v_stop - self.vel[a], -acc * self.dt, acc * self.dt)
            self.vel[a] += dv
            step = self.vel[a] * self.dt
            if abs(step) >= abs(e):
                self.ref[a], self.vel[a] = self.goal[a], 0.0
            else:
                self.ref[a] += step
            r = self.ref[a] + self.vel[a] * self.lead[a]
            self.d.ctrl[i] = gap_ctrl(r) if r <= OPEN_GAP_MM else max(
                0.0, float(np.interp(r, [OPEN_GAP_MM, ctrl_gap(0.0)], [gap_ctrl(OPEN_GAP_MM), 0.0])))


def variant_xml(props, ball, params) -> str:
    """The props MJCF with the ball / surface physics variants applied (MJCF-level, as compile-time constants
    depend on them); shared by build() and the Isaac backend's props USD."""
    spec = mujoco.MjSpec.from_file(str(props))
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
    return spec.to_xml()


def build(props, meta, ball, params):
    """scene.build with both grippers open + one-at-a-time physics variants on the ball (MJCF-level where
    compile-time constants depend on it)."""
    import scene
    p = Path(props)
    tmp = p.with_name(f"_nudge_{os.getpid()}.xml")
    tmp.write_text(variant_xml(p, ball, params))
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
    bq = slice(model.jnt_qposadr[j], model.jnt_qposadr[j] + 7)
    bv = slice(model.jnt_dofadr[j], model.jnt_dofadr[j] + 6)
    d.qpos[model.jnt_qposadr[j] + 2] += 1.0
    away = d.qpos[bq].copy()
    mujoco.mj_forward(model, d)
    z0 = P.tcp(model, d, arm)[0][2]
    pads = P._pad_geoms(model, arm, "left"), P._pad_geoms(model, arm, "right")
    d.ctrl[act] = 255.0
    for _ in range(int(2.0 / model.opt.timestep)):
        d.qpos[bq], d.qvel[bv] = away, 0.0  # pinned out of the way (it would fall back)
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
