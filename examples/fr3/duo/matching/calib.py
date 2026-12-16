"""Rig calibration from hand-guided poses (osc_sysid_plan.md §9.1): Robotiq TCP, base-to-base transform,
table plane. The arm FLOATS under FCI (RCS's zero-torque loop + libfranka gravity compensation) and is
moved by hand; the script commands no motion. FCI blocks the wrist guiding buttons, hence the floating.

Why: identification used the flange (exact FK). Deployment needs (a) the TCP the policy's poses refer
to, (b) where the two bases are relative to each other (the shared frame, arm-vs-arm checks, bimanual
tasks), (c) where the table is (workspace box, task bases, a table in the sim scene). RCS takes all
three from defaults: GRIPPER_TCP_OFFSETS[Robotiq2F85] = 0.1493 m along z, FR3_DUOMOUNT_* and no table.
They are compared here with measurements and with the MuJoCo duo scene the policies train in.

TCP (default --tcp cad): the closed 2F-85 fingertip ends, on the gripper axis, CAD_TIP_MM from the flange
(the MuJoCo duo scene's pad geometry, gripper directly on the flange). Check it once with a ruler: gripper
closed, flange face (the FR3's last metal face, under the gripper coupling) to the fingertip ends, along
the axis; pass it as --tip-mm if it differs by more than ~1 mm (an adapter plate shows up here).
The pivot fit (--tcp pivot) needs a sharp tip held rigidly in a tight conical seat; hand-held pointers in a
parallel gripper gave 4-10 mm residuals on this rig (2026-12-16), so it is optional.

Protocol (Desk: joints unlocked, FCI active; run from `sudo -iu xxl`; fingers CLOSED for every step; the
script floats the arm after you type 'float', and holds it again when it ends or on Ctrl-C):
  1. pivot   (optional, --tcp pivot) per arm: a sharp tip in a conical seat, swing the wrist >= 30 deg
             in all directions for ~30 s.   python calib.py record --arm right --mode pivot
  2. touch   per arm, the same marked points with the CENTRE OF THE CLOSED FINGERTIP ENDS (the middle of the
             ~20 mm wide flat edge, fingertips square to the surface): >= 6 points spread over the
             shared workspace, at least one raised (e.g. on a block) so they are not coplanar.
             Label them identically for both arms (p1, p2, ...). Points labelled table_* (>= 3, on the
             table surface, this arm only is fine) define the table plane.
               python calib.py record --arm right --mode touch     (Enter = record, type a label)
             Mark points as crosses on tape; line the middle of the fingertip edge up with the cross.
  3. solve:    python calib.py solve [--tip-mm <ruler>]   -> reports/calib.json
The flange pose is O_T_EE * inv(F_T_EE), so the Desk end-effector setting does not matter.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # duo_config.py (LabFrankaDuoEnv) lives one level up
OUT = HERE / "logs" / "calib"
# Closed 2F-85 in the MuJoCo duo scene (gripperright_*_pad geoms, gripper base at the flange, width 0.177 =
# pads touching): pad ends at 173.3 mm, pad (grasp) centre at 154.6 mm from the flange, on the axis.
# For comparison: RCS GRIPPER_TCP_OFFSETS[Robotiq2F85] = 149.3 mm; the driver's tcp_Z_from_opening(0) = 144.2 mm
# (finger-link geometry, not the pad end).
CAD_TIP_MM = 173.3
CAD_PAD_CENTRE_MM = 154.6
ARMS = ("right", "left")


# ---------------------------------------------------------------- read-only robot state
PIVOT_MAX_RMS_MM, PIVOT_MIN_SPREAD_DEG = 1.5, 25.0  # a pivot recording outside these is not used
MAX_FLOAT_DQ = 1.2  # rad/s on any joint while floating: stop the zero-torque loop, the robot holds
STALE_S = 0.3  # no new robot state for this long while floating = the loop died (reflex)


class StateReader:
    """Robot state of one arm, optionally floating: RCS's Franka::zero_torque_guiding() runs a 1 kHz FCI
    torque loop commanding zero torque (libfranka adds gravity compensation from the Desk mounting and
    payload), so the arm can be moved by hand with FCI on. The wrist guiding buttons don't work under FCI.
    A guard thread stops the loop (the robot then holds) if any joint exceeds MAX_FLOAT_DQ, i.e. if the arm
    starts to fall or drift instead of being guided."""

    def __init__(self, arm: str):
        import threading

        from duo_config import LabFrankaDuoEnv
        from rcs_fr3._core import hw
        ip = {"left": LabFrankaDuoEnv.left_ip, "right": LabFrankaDuoEnv.right_ip}[arm]
        self.arm = arm
        self.robot = hw.Franka(hw.FR3Config(ip=ip, ignore_realtime=LabFrankaDuoEnv.ignore_realtime))
        self.lock = threading.Lock()
        self.floating, self.fault, self._guard = False, None, None

    def float_start(self):
        import threading
        with self.lock:
            self.fault = None
            # RCS's zero-torque loop uses libfranka's default collision thresholds (20 Nm / 20 N, 10 at the
            # lower bounds), which a hand guiding the arm exceeds -> cartesian/joint reflex. The loop commands
            # zero torque, so the thresholds only see the hand: allow_high_collision raises them to 100.
            c = self.robot.get_config()
            self._high0 = c.allow_high_collision
            c.allow_high_collision = True
            self.robot.set_config(c)
            self.robot.zero_torque_guiding()
            self.floating = True
        # zero_torque_guiding() only starts a thread: if libfranka refuses the torque loop (reflex or error
        # state, joints locked, user stop) the error is stored silently and get_state() falls back to
        # readOnce(), so the arm just holds. The robot mode says whether the loop really runs.
        from rcs_fr3._core import hw
        deadline, mode = time.time() + 1.0, None
        while time.time() < deadline:
            time.sleep(0.05)
            mode = self.robot.get_state().robot_state.robot_mode
            if mode == hw.RobotMode.kMove:
                break
        if mode != hw.RobotMode.kMove:
            with self.lock:
                self.floating = False
                try:
                    self.robot.stop_control_thread()
                except Exception:  # noqa: BLE001
                    pass
            raise RuntimeError(f"{self.arm}: floating did not start, robot mode {mode}. Check Desk (joints unlocked, "
                               f"FCI active, no error; the external enable/user stop released), run recover_arm.py, retry.")
        self._guard = threading.Thread(target=self._watch, daemon=True)
        self._guard.start()
        print(f"  {self.arm} arm FLOATING (zero torque + gravity compensation, robot mode {mode}): move it by hand, "
              f"slowly", flush=True)

    def float_stop(self):
        with self.lock:
            if self.floating:
                self.floating = False
                try:
                    self.robot.stop_control_thread()
                except Exception as e:  # noqa: BLE001
                    self.fault = self.fault or f"stopping: {e}"
        if self._guard is not None:
            self._guard.join(timeout=1.0)
        if getattr(self, "_high0", None) is not None:
            try:
                c = self.robot.get_config()
                c.allow_high_collision = self._high0
                self.robot.set_config(c)
            except Exception:  # noqa: BLE001
                pass
        print(f"  {self.arm} arm holding (floating off)" + (f"; FAULT: {self.fault}" if self.fault else ""), flush=True)

    def _watch(self):
        from rcs_fr3._core import hw
        kMove = hw.RobotMode.kMove
        last_t, last_change = None, time.time()
        while self.floating:
            rs = self.robot.get_state().robot_state
            if rs.time != last_t:
                last_t, last_change = rs.time, time.time()
            elif time.time() - last_change > STALE_S:
                self.fault = "no new robot state: the zero-torque loop stopped (reflex?); run recover_arm.py"
                break
            if rs.robot_mode != kMove:
                why = ""
                try:  # the loop's libfranka exception is stored and rethrown by the next checked call
                    self.robot.get_cartesian_position()
                except Exception as e:  # noqa: BLE001
                    why = f": {e}"
                jc, cc = np.array(rs.joint_collision), np.array(rs.cartesian_collision)
                self.fault = (f"the zero-torque loop stopped (robot mode {rs.robot_mode}){why}; collision flags joint "
                              f"{jc.astype(int).tolist()} cartesian {cc.astype(int).tolist()}, last |dq| max "
                              f"{np.abs(np.array(rs.dq)).max():.2f} rad/s; run recover_arm.py")
                break
            dq = np.abs(np.array(rs.dq))
            if dq.max() > MAX_FLOAT_DQ:
                self.fault = f"joint {int(dq.argmax()) + 1} at {dq.max():.2f} rad/s while floating"
                break
            time.sleep(0.01)
        if self.fault:
            with self.lock:
                if self.floating:
                    self.floating = False
                    try:
                        self.robot.stop_control_thread()
                    except Exception:  # noqa: BLE001
                        pass
            print(f"\n!! {self.arm}: {self.fault}; floating stopped, the robot holds", flush=True)

    def flange(self) -> tuple[np.ndarray, np.ndarray]:
        if self.fault:
            raise RuntimeError(f"{self.arm}: {self.fault}")
        rs = self.robot.get_state().robot_state
        O_T_EE = np.array(rs.O_T_EE).reshape(4, 4).T
        F_T_EE = np.array(rs.F_T_EE).reshape(4, 4).T
        return O_T_EE @ np.linalg.inv(F_T_EE), np.array(rs.q)


def floating_session(r: StateReader):
    """Prompt, then float; the caller stops it in a finally."""
    print(f"The {r.arm} arm will FLOAT under FCI: zero torque with gravity compensation. Before going on, check that\n"
          f"Desk's arm mounting and payload are set for this arm. If they're wrong, the arm sags or drifts when it\n"
          f"floats. Hold the arm with both hands; a guard stops floating above {MAX_FLOAT_DQ} rad/s on any joint.")
    if input("Hold the arm, then type 'float': ").strip() != "float":
        raise SystemExit("aborted")
    r.float_start()


def cmd_record(a):
    r = StateReader(a.arm)
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        floating_session(r)
        _record(a, r)
    finally:
        r.float_stop()


def _record(a, r: StateReader):
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = OUT / f"{a.mode}_{stamp}_{a.arm}.json"
    print(f"{a.arm} arm floating; gripper closed.")
    if a.mode == "pivot":
        input("Pointer tip seated in the dent? Press Enter and START TILTING right away: ~30 deg forward, back, left,\n"
              "right and in circles, plus some twist, for ~30 s (Ctrl-C to stop early) ")
        poses, t0 = [], time.time()
        try:
            while time.time() - t0 < a.seconds:
                T, q = r.flange()
                poses.append({"T": T.tolist(), "q": q.tolist(), "t": time.time() - t0})
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass
        data = {"arm": a.arm, "mode": "pivot", "poses": poses}
        res = solve_pivot([np.array(p["T"]) for p in poses])
        print(f"  {res['n_used']}/{len(poses)} poses used; TCP in flange {np.round(res['tcp_flange_m'], 4)} m, residual rms "
              f"{res['rms_mm']:.2f} mm, max {res['max_mm']:.2f} mm, orientation spread {res['spread_deg']:.0f} deg")
        if not pivot_ok(res):
            print(f"  REDO: needs rms <= {PIVOT_MAX_RMS_MM} mm (the tip stayed in a FIXED divot) and spread >= "
                  f"{PIVOT_MIN_SPREAD_DEG:.0f} deg (tilt the wrist in several directions); solve will skip this recording")
    else:
        pts = []
        if a.resume:
            prev = latest("touch", a.arm)
            if prev:
                out, pts = OUT / prev["file"], prev["points"]
                print(f"resuming {prev['file']}: {[p['label'] for p in pts]}  (re-using a label replaces that point)")
        print("For each point: put the centre of the closed fingertip ends on it, fingertips square to the surface,\n"
              "touching lightly; hold still, type its label and Enter (empty label = done).")
        def save():
            out.write_text(json.dumps({"arm": a.arm, "mode": "touch", "points": pts}, indent=1))
        while True:
            try:
                lab = input("label> ").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if not lab:
                break
            if r.fault:
                print(f"  not recorded: {r.fault}")
                break
            Ts = []
            for _ in range(10):
                Ts.append(r.flange()[0])
                time.sleep(0.02)
            spread = np.ptp([T[:3, 3] for T in Ts], 0).max() * 1e3
            T, q = r.flange()
            pts = [p for p in pts if p["label"] != lab]
            pts.append({"label": lab, "T": np.mean(Ts, 0).tolist(), "q": q.tolist(), "spread_mm": float(spread)})
            save()  # after every point, so a reflex or Ctrl-C loses nothing
            print(f"  {lab}: flange at {np.round(np.mean(Ts, 0)[:3, 3], 4)}  (moved {spread:.2f} mm while recording)")
        if not pts:
            print("no points recorded")
            return
        save()
        print(f"  {len(pts)} points: {[p['label'] for p in pts]} -> {out}")
        return
    out.write_text(json.dumps(data, indent=1))
    print(f"-> {out}")


# ---------------------------------------------------------------- solvers
def solve_pivot(Ts: list[np.ndarray]) -> dict:
    """Pivot fit with the lead-in removed: samples whose tip is > 3x the median residual (and > 3 mm) from
    the pivot are dropped and the fit repeated, at most 3 times; keeps >= 60 % of the samples."""
    keep = np.arange(len(Ts))
    for _ in range(3):
        r = _pivot_fit([Ts[i] for i in keep])
        res = np.linalg.norm([Ts[i][:3, :3] @ r["tcp_flange_m"] + Ts[i][:3, 3] - r["pivot_base_m"] for i in keep], axis=1)
        good = res <= max(3 * np.median(res), 3e-3)
        if good.all() or good.sum() < 0.6 * len(Ts):
            break
        keep = keep[good]
    r = _pivot_fit([Ts[i] for i in keep])
    return {**r, "n_used": int(len(keep)), "n": len(Ts)}


def _pivot_fit(Ts: list[np.ndarray]) -> dict:
    """R_i t + p_i = c for all i: t = tip in the flange frame, c = the pivot point in the base frame."""
    A = np.vstack([np.hstack([T[:3, :3], -np.eye(3)]) for T in Ts])
    b = -np.concatenate([T[:3, 3] for T in Ts])
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    t, c = x[:3], x[3:]
    res = np.array([T[:3, :3] @ t + T[:3, 3] - c for T in Ts])
    z = np.array([T[:3, 2] for T in Ts])
    spread = np.degrees(np.arccos(np.clip(z @ z.mean(0) / np.linalg.norm(z.mean(0)), -1, 1))).max()
    return {"tcp_flange_m": t, "pivot_base_m": c, "rms_mm": float(np.sqrt((res ** 2).sum(1).mean()) * 1e3),
            "max_mm": float(np.linalg.norm(res, axis=1).max() * 1e3), "spread_deg": float(spread), "n": len(Ts)}


def pivot_ok(res: dict) -> bool:
    return res["rms_mm"] <= PIVOT_MAX_RMS_MM and res["spread_deg"] >= PIVOT_MIN_SPREAD_DEG


def kabsch(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """T (4x4) minimising sum |P_i - (R Q_i + t)|^2."""
    mp, mq = P.mean(0), Q.mean(0)
    H = (Q - mq).T @ (P - mp)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, mp - R @ mq
    return T


def plane(P: np.ndarray) -> dict:
    c = P.mean(0)
    n = np.linalg.svd(P - c)[2][-1]
    n = n if n[2] >= 0 else -n
    return {"point": c, "normal": n, "rms_mm": float(np.sqrt(np.mean(((P - c) @ n) ** 2)) * 1e3)}


def rot_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def sim_bases() -> dict[str, np.ndarray]:
    """World pose of each arm's base (link0) in the MuJoCo duo scene the policies train in."""
    import mujoco as mj
    from config import q_home
    from sim_env import get_sim, make_sim_env, reset_arms
    env = make_sim_env()
    reset_arms(env, {a: q_home(a) for a in ARMS})
    m, d = get_sim(env).model, get_sim(env).data
    mj.mj_forward(m, d)
    out = {}
    for a in ARMS:
        b = m.body(f"robot{a}_fr3_link0").id
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = d.xmat[b].reshape(3, 3), d.xpos[b]
        out[a] = T
    env.close()
    return out


def latest(mode: str, arm: str) -> dict | None:
    fs = sorted(OUT.glob(f"{mode}_*_{arm}.json"))
    return json.loads(fs[-1].read_text()) | {"file": fs[-1].name} if fs else None


def cmd_solve(a):
    import rcs
    from metrics import REPORT_DIR
    rep = {"rcs_default_tcp_m": np.asarray(rcs.GRIPPER_TCP_OFFSETS[rcs.common.GripperType.Robotiq2F85].translation()).tolist()}
    tcp = {}
    tip_mm = a.tip_mm if a.tip_mm is not None else CAD_TIP_MM
    rep["tcp_source"] = a.tcp
    rep["fingertip_end_flange_m"] = [0.0, 0.0, tip_mm / 1e3]
    rep["tip_mm"] = {"used": tip_mm, "cad": CAD_TIP_MM, "ruler": a.tip_mm,
                     "pad_centre_mm": tip_mm - (CAD_TIP_MM - CAD_PAD_CENTRE_MM)}
    if a.tip_mm is not None and abs(a.tip_mm - CAD_TIP_MM) > 3:
        print(f"!! ruler {a.tip_mm} mm vs CAD {CAD_TIP_MM} mm: the gripper is not mounted as the sim models it "
              f"(adapter plate?); fix the sim's gripper attachment before training")
    for arm in ARMS if a.tcp == "pivot" else []:
        pv, s = None, None
        for f in sorted(OUT.glob(f"pivot_*_{arm}.json"), reverse=True):  # the latest recording that passes
            d = json.loads(f.read_text())
            if len(d["poses"]) < 20:
                continue
            r = solve_pivot([np.array(p["T"]) for p in d["poses"]])
            if pivot_ok(r):
                pv, s = d | {"file": f.name}, r
                break
            print(f"skip {f.name}: pivot rms {r['rms_mm']:.1f} mm, spread {r['spread_deg']:.0f} deg")
        if pv:
            tcp[arm] = s["tcp_flange_m"]
            tip = s["tcp_flange_m"] - np.array([0, 0, a.pointer_mm / 1e3])  # pointer tip -> closed fingertip centre
            rep[f"tcp_{arm}"] = {**{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in s.items()}, "file": pv["file"],
                                 "pointer_mm": a.pointer_mm, "fingertip_flange_m": tip.tolist(),
                                 "fingertip_vs_rcs_default_mm": ((tip - rep["rcs_default_tcp_m"]) * 1e3).tolist()}
            print(f"  closed-fingertip centre (pointer tip - {a.pointer_mm} mm along z): {np.round(tip * 1e3, 1)} mm")
            print(f"TCP {arm}: {np.round(s['tcp_flange_m'] * 1e3, 1)} mm in the flange (RCS default "
                  f"{np.round(np.array(rep['rcs_default_tcp_m']) * 1e3, 1)}), pivot rms {s['rms_mm']:.2f} mm, spread {s['spread_deg']:.0f} deg")
    if a.tcp == "pivot" and not tcp:
        print("no usable pivot data: touch points use the CAD fingertip ends")
    print(f"touch TCP: closed fingertip ends, {tip_mm} mm along the flange z ("
          f"{'ruler' if a.tip_mm is not None else 'CAD'}) unless a pivot result is listed above")
    pts = {}
    for arm in ARMS:
        t = tcp.get(arm, np.array([0.0, 0.0, tip_mm / 1e3]))
        tp = latest("touch", arm)
        if tp:
            pts[arm] = {p["label"]: (np.array(p["T"])[:3, :3] @ t + np.array(p["T"])[:3, 3]) for p in tp["points"]}
    sb = sim_bases()
    T_L_R_sim = np.linalg.inv(sb["left"]) @ sb["right"]
    if all(a in pts for a in ARMS):
        common = sorted(set(pts["left"]) & set(pts["right"]))
        common = [c for c in common if not c.startswith("table")] or common
        if len(common) >= 3:
            P = np.array([pts["left"][c] for c in common])
            Q = np.array([pts["right"][c] for c in common])
            T = kabsch(P, Q)  # right base in the left base frame
            res = np.linalg.norm(P - (Q @ T[:3, :3].T + T[:3, 3]), axis=1) * 1e3
            dT = np.linalg.inv(T_L_R_sim) @ T
            rep["right_base_in_left_base"] = {"T": T.tolist(), "points": common, "residual_mm": res.tolist(),
                                              "sim_T": T_L_R_sim.tolist(),
                                              "vs_sim_mm": float(np.linalg.norm(dT[:3, 3]) * 1e3),
                                              "vs_sim_deg": rot_deg(dT[:3, :3])}
            print(f"right base in left base from {len(common)} points: residual rms {np.sqrt(np.mean(res ** 2)):.2f} mm "
                  f"(max {res.max():.2f}); vs the sim scene: {np.linalg.norm(dT[:3, 3]) * 1e3:.1f} mm, {rot_deg(dT[:3, :3]):.2f} deg")
        else:
            print(f"need >= 3 common labels between the arms, have {common}")
    for arm in pts:
        labs = [k for k in pts[arm] if k.startswith("table")]
        while len(labs) > 3:  # drop the worst table point while it is > 5 mm off the plane of the rest
            off = {k: abs((pts[arm][k] - (q := plane(np.array([pts[arm][j] for j in labs if j != k])))["point"]) @ q["normal"])
                   for k in labs}
            worst = max(off, key=off.get)
            if off[worst] < 5e-3:
                break
            print(f"table from {arm}: dropping {worst}, {off[worst] * 1e3:.1f} mm off the plane of the other table points")
            labs.remove(worst)
        tab = np.array([pts[arm][k] for k in labs])
        if len(tab) >= 3:
            pl = plane(tab)
            Tw = sb[arm]
            c_w, n_w = Tw[:3, :3] @ pl["point"] + Tw[:3, 3], Tw[:3, :3] @ pl["normal"]
            rep[f"table_from_{arm}"] = {"point_base": pl["point"].tolist(), "normal_base": pl["normal"].tolist(),
                                        "point_world": c_w.tolist(), "normal_world": n_w.tolist(), "rms_mm": pl["rms_mm"],
                                        "tilt_vs_world_z_deg": float(np.degrees(np.arccos(abs(n_w[2]))))}
            print(f"table from {arm}: world z {c_w[2]:.4f} m at {np.round(c_w[:2], 3)}, tilt {rep[f'table_from_{arm}']['tilt_vs_world_z_deg']:.2f} deg, "
                  f"flatness rms {pl['rms_mm']:.2f} mm (sim world frame)")
    (REPORT_DIR / "calib.json").write_text(json.dumps(rep, indent=1, default=float))
    print(f"-> {REPORT_DIR / 'calib.json'}")


def selftest():
    """Synthetic data: known TCP, pivot and base transform are recovered."""
    rng = np.random.default_rng(0)
    import cv2

    def rv(v):
        return cv2.Rodrigues(np.asarray(v, float))[0]
    flip = rv([np.pi, 0, 0])
    t_true, c = np.array([0.002, -0.001, 0.151]), np.array([0.5, 0.1, 0.2])
    Ts = []
    for _ in range(200):
        R = rv(rng.normal(size=3) * 0.35) @ flip
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, c - R @ t_true + rng.normal(scale=3e-4, size=3)
        Ts.append(T)
    s = solve_pivot(Ts)
    assert np.allclose(s["tcp_flange_m"], t_true, atol=5e-4), s
    T_true = np.eye(4)
    T_true[:3, :3], T_true[:3, 3] = rv(np.radians([3, -2, 179])), [0.02, -0.71, 0.01]
    Q = rng.uniform(-0.3, 0.6, (8, 3))
    P = Q @ T_true[:3, :3].T + T_true[:3, 3] + rng.normal(scale=5e-4, size=(8, 3))
    T = kabsch(P, Q)
    assert np.linalg.norm(T[:3, 3] - T_true[:3, 3]) < 2e-3 and rot_deg(T[:3, :3].T @ T_true[:3, :3]) < 0.3
    pl = plane(np.c_[rng.uniform(size=(5, 2)), np.full(5, 0.03)])
    assert abs(pl["normal"][2] - 1) < 1e-9
    print(f"selftest ok: pivot rms {s['rms_mm']:.2f} mm, tcp err {np.linalg.norm(s['tcp_flange_m'] - t_true) * 1e3:.2f} mm; "
          f"kabsch err {np.linalg.norm(T[:3, 3] - T_true[:3, 3]) * 1e3:.2f} mm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--arm", choices=ARMS, required=True)
    r.add_argument("--mode", choices=["pivot", "touch"], required=True)
    r.add_argument("--seconds", type=float, default=30.0)
    r.add_argument("--resume", action="store_true", help="touch: add to this arm's latest touch file")
    sv = sub.add_parser("solve")
    sv.add_argument("--tcp", choices=["cad", "pivot"], default="cad",
                    help="cad: closed fingertip ends on the axis (CAD_TIP_MM or --tip-mm); pivot: the latest passing pivot fit")
    sv.add_argument("--tip-mm", type=float, default=None,
                    help=f"ruler: flange face to the closed fingertip ends along the axis (default CAD {CAD_TIP_MM})")
    sv.add_argument("--pointer-mm", type=float, default=0.0,
                    help="how far the pointer tip sticks out past the closed fingertips (calipers); 0 = no pointer")
    sub.add_parser("selftest")
    a = ap.parse_args()
    {"record": cmd_record, "solve": cmd_solve, "selftest": lambda _: selftest()}[a.cmd](a)


if __name__ == "__main__":
    main()
