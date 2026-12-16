"""Camera extrinsics for the duo (osc_sysid_plan.md §9.1): wrist cameras (eye-in-hand) and fixed scene
cameras (eye-to-hand), with one ChArUco board. The arm floats (calib.StateReader) and is moved by hand.

RCS's own camera calibration (rcs_realsense FR3BaseArucoCalibration) assumes a 3D-printed marker
around a single upright FR3's mounting plate, which the tilted duo mount does not have. Here:
  1. board    print the board (A4/Letter at 100 %), glue it flat, fix it on the table where both a
              wrist camera and the scene cameras see it. Measure one square with calipers.
                python calib_cam.py board                           -> logs/calib/charuco_board.png
  2. wrist    per arm (the arm floats): move it by hand so the wrist camera sees the board from >= 12 views (tilt the camera
              >= 20 deg between views, vary the distance 25-50 cm); Enter captures one view.
                python calib_cam.py wrist --arm right [--square-mm 30.0]   (camera: the arm's wrist D405,
                                                        duo_config.LabFrankaDuoEnv.wrist_camera_serials)
              -> T_flange_cam (hand-eye, AX = XB), plus the board pose in the base frame
  3. scene    the board must not have moved since step 2:
                python calib_cam.py scene --name head --camera zed:<serial> --via right
              -> T_base_cam = T_base_board (from the wrist solution of the --via arm) * T_board_cam,
                 and in the sim world frame (MuJoCo duo scene) next to the sim's camera of that name
  4. solve:     python calib_cam.py solve  -> reports/calib_cam.json (all methods; consistency check)

Cameras come through RCS's HardwareCamera interface (rcs_realsense / rcs_zed; install those extensions
and their SDKs first). Intrinsics: the camera's factory calibration; for RealSense also its distortion
(realsense_factory_intrinsics). RCS's rcs_realsense used the image centre as principal point until 2026-12-16.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # duo_config.py lives one level up
OUT = HERE / "logs" / "calib"
BOARDS = {  # --board; square/marker as printed (measure the square and pass --square-mm if unsure)
    "print7x5": {"squares": (7, 5), "square_m": 0.030, "marker_m": 0.022, "dict": cv2.aruco.DICT_5X5_100},
    # ids 0-34; designed 25.4 / 19.05 mm, printed at 95.8 %: 146.0 mm over 6 squares (calipers, 2026-12-16)
    "lab7x10": {"squares": (7, 10), "square_m": 0.024333, "marker_m": 0.018250, "dict": cv2.aruco.DICT_5X5_100},
}
BOARD = dict(BOARDS["lab7x10"])
# Layout of the printed board, found on the first image (see board_pose): (squares_x, squares_y) order and
# OpenCV's legacy ChArUco pattern (boards made before OpenCV 4.6 with an even row count differ).
LAYOUT: dict = {"squares": None, "legacy": None}


def set_board(name: str):
    BOARD.clear()
    BOARD.update(BOARDS[name], name=name)
    LAYOUT.update(squares=None, legacy=None)
METHODS = {"tsai": cv2.CALIB_HAND_EYE_TSAI, "park": cv2.CALIB_HAND_EYE_PARK, "horaud": cv2.CALIB_HAND_EYE_HORAUD,
           "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS}


def board(square_m: float | None = None, squares: tuple | None = None, legacy: bool | None = None):
    sq = square_m or BOARD["square_m"]
    d = cv2.aruco.getPredefinedDictionary(BOARD["dict"])
    b = cv2.aruco.CharucoBoard(squares or LAYOUT["squares"] or BOARD["squares"], sq,
                               BOARD["marker_m"] * sq / BOARD["square_m"], d)
    leg = LAYOUT["legacy"] if legacy is None else legacy
    if leg:
        b.setLegacyPattern(True)
    return b


def _pose_with(b, gray, K, dist):
    corners, ids, _, _ = cv2.aruco.CharucoDetector(b).detectBoard(gray)
    if ids is None or len(ids) < 8:
        return None
    obj, imgp = b.matchImagePoints(corners, ids)
    ok, rvec, tvec = cv2.solvePnP(obj, imgp, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - imgp.reshape(-1, 2)) ** 2, 1))))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    return T, len(ids), err


def board_pose(img: np.ndarray, K: np.ndarray, dist: np.ndarray, square_m: float) -> tuple[np.ndarray, int] | None:
    """T_cam_board from one image; None if fewer than 8 ChArUco corners. On the first detection the board
    layout (column/row order, legacy pattern) is chosen as the variant with the most corners and a
    reprojection error < 1 px, then kept."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if LAYOUT["squares"] is None:
        sx, sy = BOARD["squares"]
        best = None
        for sq in {(sx, sy), (sy, sx)}:
            for leg in (False, True):
                r = _pose_with(board(square_m, sq, leg), gray, K, dist)
                if r and r[2] < 1.0 and (best is None or (r[1], -r[2]) > (best[0][1], -best[0][2])):
                    best = (r, sq, leg)
        if best is None:
            return None
        LAYOUT.update(squares=best[1], legacy=best[2])
        print(f"  board layout: {best[1][0]}x{best[1][1]} squares, legacy pattern {best[2]} "
              f"({best[0][1]} corners, reprojection {best[0][2]:.2f} px)", flush=True)
    r = _pose_with(board(square_m), gray, K, dist)
    return None if r is None else (r[0], r[1])


# ---------------------------------------------------------------- devices
def open_camera(spec: str):
    """'realsense:<serial>' or 'zed:<serial>' -> (camera set, name)."""
    from rcs._core import common
    kind, ident = spec.split(":", 1)
    cfg = {"cam": common.BaseCameraConfig(identifier=ident, frame_rate=30, resolution_width=1280, resolution_height=720)}
    calib_K, calib_dist = None, np.zeros(5)
    if kind == "realsense":
        from rcs_realsense.camera import RealSenseCameraSet
        calib_K, calib_dist = realsense_factory_intrinsics(ident)
        cam = RealSenseCameraSet(cfg)
    elif kind == "zed":
        from rcs_zed.camera import ZEDCameraSet
        cam = ZEDCameraSet(cfg, enable_depth=False, enable_imu=False)
    else:
        raise SystemExit(f"unknown camera kind {kind}")
    cam.open()
    cam.calib_K, cam.calib_dist = calib_K, calib_dist
    return cam, "cam"


def realsense_factory_intrinsics(serial: str, w: int = 1280, h: int = 720) -> tuple[np.ndarray, np.ndarray]:
    """Factory colour intrinsics + distortion (D4xx colour: inverse Brown-Conrady, OpenCV-compatible order),
    read from the device's stream profiles without streaming (a separate pipeline session before RCS opens
    the camera left the D405s hanging until a hardware reset)."""
    import pyrealsense2 as rs
    for dev in rs.context().query_devices():
        if dev.get_info(rs.camera_info.serial_number) != serial:
            continue
        for sensor in dev.query_sensors():
            for prof in sensor.get_stream_profiles():
                if prof.stream_type() != rs.stream.color or prof.format() != rs.format.rgb8:
                    continue
                vp = prof.as_video_stream_profile()
                if vp.width() == w and vp.height() == h:
                    i = vp.get_intrinsics()
                    K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1.0]])
                    return K, np.array(i.coeffs, float)
        raise SystemExit(f"RealSense {serial}: no {w}x{h} rgb8 colour profile")
    raise SystemExit(f"RealSense {serial} not connected")


def grab(cam, name) -> tuple[np.ndarray, np.ndarray]:
    f = cam.poll_frame(name).camera.color
    K = getattr(cam, "calib_K", None)
    K = np.asarray(f.intrinsics, float)[:3, :3] if K is None else K
    return np.asarray(f.data), K


def capture(a, with_robot: bool):
    from calib import StateReader
    cam, name = open_camera(a.camera)
    r = StateReader(a.arm) if with_robot else None
    if r is not None:
        from calib import floating_session
        floating_session(r)
    views = list(getattr(a, "views0", None) or [])
    if views:
        print(f"resuming with {len(views)} saved views")
    print("Enter = capture a view, 'q' + Enter = done." + (" Hand-guide the arm between views." if with_robot else ""))
    try:
        while True:
            if input(f"view {len(views) + 1}> ").strip().lower() == "q":
                break
            if r is not None and not wait_still(r):
                print("  the arm is still moving (> 0.01 rad/s): hold it still (or let go) and retry")
                continue
            T_f0 = r.flange()[0] if r is not None else None
            Ts, n, K = [], 0, None
            for _ in range(5):
                img, K = grab(cam, name)
                res = board_pose(img, K, getattr(cam, "calib_dist", np.zeros(5)), a.square_mm / 1e3)
                if res:
                    Ts.append(res[0])
                    n = res[1]
            if len(Ts) < 3:
                print("  board not found (need >= 8 corners in 3 of 5 frames); move and retry")
                continue
            T_cam_board = np.mean(Ts, 0)
            T_cam_board[:3, :3] = np.linalg.svd(T_cam_board[:3, :3])[0] @ np.linalg.svd(T_cam_board[:3, :3])[2]
            v = {"T_cam_board": T_cam_board.tolist(), "corners": n, "K": K.tolist(), "dist": np.asarray(getattr(cam, "calib_dist", np.zeros(5))).tolist()}
            if r is not None:
                T_f1 = r.flange()[0]
                moved = np.linalg.norm(T_f1[:3, 3] - T_f0[:3, 3]) * 1e3
                if moved > 0.5:
                    print(f"  the flange moved {moved:.1f} mm during the capture: discarded, hold still and retry")
                    continue
                v["T_base_flange"] = T_f1.tolist()
                v["q"] = list(map(float, r.robot.get_state().robot_state.q))  # to diagnose arm-kinematics effects
                # view diversity: rotation of the camera (= of the flange) to the nearest earlier view
                Rs = [np.array(w["T_base_flange"])[:3, :3] for w in views]
                near = min((np.degrees(np.arccos(np.clip((np.trace(Rw.T @ T_f1[:3, :3]) - 1) / 2, -1, 1))) for Rw in Rs), default=None)
            views.append(v)
            if getattr(a, "save", None):
                a.save(views)  # after every view: a reflex or Ctrl-C keeps what was captured
            dist_cm = np.linalg.norm(T_cam_board[:3, 3]) * 100
            print(f"  ok view {len(views)}: {n} corners, board {dist_cm:.0f} cm from the camera"
                  + ("" if r is None or near is None else f", {near:.0f} deg from the nearest earlier view"
                     + ("   (< 15 deg: tilt more for the next one)" if near < 15 else "")))
    finally:
        cam.close()
        if r is not None:
            r.float_stop()
    return views


def wait_still(r, tol: float = 0.01, hold_s: float = 0.3, timeout_s: float = 5.0) -> bool:
    """True once every joint stays below tol rad/s for hold_s (the floating arm settles in ~1 s)."""
    t0 = t_still = time.time()
    while time.time() - t0 < timeout_s:
        dq = np.abs(np.array(r.robot.get_state().robot_state.dq))
        now = time.time()
        if dq.max() > tol:
            t_still = now
        elif now - t_still >= hold_s:
            return True
        time.sleep(0.01)
    return False


def cmd_board(a):
    sx, sy = BOARD["squares"]
    img = board(a.square_mm / 1e3).generateImage((sx * 150, sy * 150), marginSize=60)
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "charuco_board.png"), img)
    print(f"-> {OUT / 'charuco_board.png'}  ({sx}x{sy} squares, DICT_5X5_100; print so one square is {a.square_mm} mm, then measure)")


def cmd_wrist(a):
    if not a.camera:
        from duo_config import LabFrankaDuoEnv
        a.camera = f"realsense:{LabFrankaDuoEnv.wrist_camera_serials[f'{a.arm}_wrist']}"
        print(f"{a.arm} wrist camera: {a.camera}")
    OUT.mkdir(parents=True, exist_ok=True)
    prev = sorted(OUT.glob(f"wrist_*_{a.arm}.json"))
    if a.resume and prev:
        out = prev[-1]
        a.views0 = json.loads(out.read_text())["views"]
    else:
        out = OUT / f"wrist_{time.strftime('%Y%m%d-%H%M%S')}_{a.arm}.json"
    a.save = lambda vs: out.write_text(json.dumps({"arm": a.arm, "camera": a.camera, "square_mm": a.square_mm, "views": vs}, indent=1))
    try:
        views = capture(a, with_robot=True)
    except KeyboardInterrupt:
        print(f"\ninterrupted; views so far are in {out} (continue with --resume)")
        return
    a.save(views)
    print(f"-> {out}")
    if len(views) >= 6:
        s = solve_hand_eye([np.array(v["T_base_flange"]) for v in views], [np.array(v["T_cam_board"]) for v in views])
        print_hand_eye(s)


def cmd_scene(a):
    views = capture(a, with_robot=False)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"scene_{time.strftime('%Y%m%d-%H%M%S')}_{a.name}.json"
    out.write_text(json.dumps({"name": a.name, "camera": a.camera, "via": a.via, "square_mm": a.square_mm, "views": views}, indent=1))
    print(f"-> {out}")


# ---------------------------------------------------------------- solvers
def solve_hand_eye(T_base_flange: list[np.ndarray], T_cam_board: list[np.ndarray]) -> dict:
    """X = T_flange_cam for every OpenCV method; consistency = spread of T_base_board over the views."""
    Rg = [T[:3, :3] for T in T_base_flange]
    tg = [T[:3, 3] for T in T_base_flange]
    Rt = [T[:3, :3] for T in T_cam_board]
    tt = [T[:3, 3] for T in T_cam_board]
    out = {}
    for name, m in METHODS.items():
        R, t = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=m)
        X = np.eye(4)
        X[:3, :3], X[:3, 3] = R, t.ravel()
        Tb = [Tf @ X @ Tc for Tf, Tc in zip(T_base_flange, T_cam_board)]
        P = np.array([T[:3, 3] for T in Tb])
        ang = [np.degrees(np.arccos(np.clip((np.trace(Tb[0][:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1))) for T in Tb]
        Tm = np.mean(Tb, 0)
        U, _, Vt = np.linalg.svd(Tm[:3, :3])
        Tm[:3, :3] = U @ Vt
        out[name] = {"T_flange_cam": X, "T_base_board": Tm,
                     "board_spread_mm": float(np.sqrt(((P - P.mean(0)) ** 2).sum(1).mean()) * 1e3),
                     "board_spread_deg": float(np.max(ang))}
    best = min(out, key=lambda k: out[k]["board_spread_mm"])
    return {"methods": out, "best": best, "n_views": len(T_base_flange)}


def print_hand_eye(s):
    for k, v in s["methods"].items():
        print(f"  {k:10s} T_flange_cam t = {np.round(v['T_flange_cam'][:3, 3] * 1e3, 1)} mm   board spread "
              f"{v['board_spread_mm']:.2f} mm / {v['board_spread_deg']:.2f} deg{'   <- best' if k == s['best'] else ''}")


def sim_camera(name: str) -> dict:
    """The MuJoCo duo scene's camera of this name: world pose and, for wrist cameras, pose in the flange."""
    import mujoco as mj
    from calib import ARMS, sim_bases
    from config import q_home
    from sim_env import get_sim, make_sim_env, reset_arms
    env = make_sim_env()
    reset_arms(env, {a: q_home(a) for a in ARMS})
    m, d = get_sim(env).model, get_sim(env).data
    mj.mj_forward(m, d)
    try:
        c = m.camera(name).id
    except KeyError:
        env.close()
        return {}
    Tw = np.eye(4)
    # MuJoCo cameras look along -z with y up; OpenCV along +z with y down: flip y and z
    Tw[:3, :3], Tw[:3, 3] = d.cam_xmat[c].reshape(3, 3) @ np.diag([1, -1, -1]), d.cam_xpos[c]
    out = {"T_world_cam_cv": Tw}
    for a in ARMS:
        if name.startswith(a):
            from backends import FLANGE_Z
            l7 = m.body(f"robot{a}_fr3_link7").id
            T7 = np.eye(4)
            T7[:3, :3], T7[:3, 3] = d.xmat[l7].reshape(3, 3), d.xpos[l7]
            Tf = T7 @ np.r_[np.c_[np.eye(3), [0, 0, FLANGE_Z]], [[0, 0, 0, 1]]]
            out["T_flange_cam_cv"] = np.linalg.inv(Tf) @ Tw
    env.close()
    return out


def rescale_views(d: dict, square_mm: float | None) -> list:
    """Views captured with one square size, re-expressed for the measured one: the board pose from PnP scales
    exactly with the object points, so only the camera-to-board translation changes."""
    rec = d.get("square_mm")
    square_mm = square_mm or BOARD["square_m"] * 1e3  # default: the board preset (as measured)
    if not square_mm or not rec or abs(square_mm - rec) < 1e-9:
        return d["views"]
    f = square_mm / rec
    out = []
    for v in d["views"]:
        T = np.array(v["T_cam_board"])
        T[:3, 3] *= f
        out.append({**v, "T_cam_board": T.tolist()})
    print(f"  views rescaled from {rec} to {square_mm} mm squares (x{f:.4f})")
    return out


def cmd_solve(a):
    from calib import ARMS, rot_deg, sim_bases
    from metrics import REPORT_DIR
    rep, board_in_base = {}, {}
    sb = sim_bases()
    for arm in ARMS:
        fs = sorted(OUT.glob(f"wrist_*_{arm}.json"))
        if not fs:
            continue
        d = json.loads(fs[-1].read_text())
        d["views"] = rescale_views(d, a.square_mm)
        s = solve_hand_eye([np.array(v["T_base_flange"]) for v in d["views"]], [np.array(v["T_cam_board"]) for v in d["views"]])
        print(f"== wrist camera {arm} ({fs[-1].name}, {s['n_views']} views)")
        print_hand_eye(s)
        best = s["methods"][s["best"]]
        board_in_base[arm] = best["T_base_board"]
        simc = sim_camera(f"{arm}_wrist")
        cmp = {}
        if "T_flange_cam_cv" in simc:
            dT = np.linalg.inv(simc["T_flange_cam_cv"]) @ best["T_flange_cam"]
            cmp = {"vs_sim_mm": float(np.linalg.norm(dT[:3, 3]) * 1e3), "vs_sim_deg": rot_deg(dT[:3, :3])}
            print(f"  vs the sim camera '{arm}_wrist': {cmp['vs_sim_mm']:.1f} mm, {cmp['vs_sim_deg']:.2f} deg")
        rep[f"wrist_{arm}"] = {"file": fs[-1].name, "best": s["best"], "n_views": s["n_views"], **cmp,
                               "methods": {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()}
                                           for k, v in s["methods"].items()}}
    if len(board_in_base) == 2:  # the same board seen from both arms: an independent base-to-base check
        T = board_in_base["left"] @ np.linalg.inv(board_in_base["right"])
        dT = np.linalg.inv(np.linalg.inv(sb["left"]) @ sb["right"]) @ T
        rep["right_base_in_left_base_via_board"] = {"T": T.tolist(), "vs_sim_mm": float(np.linalg.norm(dT[:3, 3]) * 1e3),
                                                    "vs_sim_deg": rot_deg(dT[:3, :3])}
        print(f"right base in left base via the board: vs the sim scene {np.linalg.norm(dT[:3, 3]) * 1e3:.1f} mm, {rot_deg(dT[:3, :3]):.2f} deg")
    for f in sorted(OUT.glob("scene_*.json")):
        d = json.loads(f.read_text())
        d["views"] = rescale_views(d, a.square_mm)
        if d["via"] not in board_in_base:
            print(f"{f.name}: no wrist solution for --via {d['via']}")
            continue
        Tcb = [np.array(v["T_cam_board"]) for v in d["views"]]
        T_base_cam = [board_in_base[d["via"]] @ np.linalg.inv(T) for T in Tcb]
        Tm = np.mean(T_base_cam, 0)
        U, _, Vt = np.linalg.svd(Tm[:3, :3])
        Tm[:3, :3] = U @ Vt
        Tw = sb[d["via"]] @ Tm
        simc = sim_camera(d["name"])
        cmp = {}
        if "T_world_cam_cv" in simc:
            dT = np.linalg.inv(simc["T_world_cam_cv"]) @ Tw
            cmp = {"vs_sim_mm": float(np.linalg.norm(dT[:3, 3]) * 1e3), "vs_sim_deg": rot_deg(dT[:3, :3])}
        rep[f"scene_{d['name']}"] = {"file": f.name, "T_base_cam": Tm.tolist(), "base": d["via"], "T_world_cam": Tw.tolist(), **cmp}
        print(f"scene camera {d['name']}: world position {np.round(Tw[:3, 3], 3)} m" +
              (f"; vs the sim camera: {cmp['vs_sim_mm']:.1f} mm, {cmp['vs_sim_deg']:.2f} deg" if cmp else ""))
    (REPORT_DIR / "calib_cam.json").write_text(json.dumps(rep, indent=1, default=float))
    print(f"-> {REPORT_DIR / 'calib_cam.json'}")


def selftest():
    """Synthetic eye-in-hand data: the known T_flange_cam is recovered, and the board renders/detects."""
    rng = np.random.default_rng(1)
    rv = lambda v: cv2.Rodrigues(np.asarray(v, float))[0]  # noqa: E731
    X = np.eye(4)
    X[:3, :3], X[:3, 3] = rv([0.05, -0.1, 1.6]), [0.06, 0.0, 0.04]
    B = np.eye(4)
    B[:3, 3] = [0.55, 0.05, 0.0]
    Tf, Tc = [], []
    for _ in range(15):
        T = np.eye(4)
        T[:3, :3] = rv(rng.normal(size=3) * 0.3) @ rv([np.pi, 0, 0])
        T[:3, 3] = B[:3, 3] + [0, 0, 0.4] + rng.normal(scale=0.08, size=3)
        Tf.append(T)
        C = np.linalg.inv(T @ X) @ B
        C[:3, 3] += rng.normal(scale=5e-4, size=3)
        C[:3, :3] = C[:3, :3] @ rv(rng.normal(scale=2e-3, size=3))
        Tc.append(C)
    s = solve_hand_eye(Tf, Tc)
    e = np.linalg.norm(s["methods"][s["best"]]["T_flange_cam"][:3, 3] - X[:3, 3]) * 1e3
    assert e < 3, e
    img = board().generateImage((7 * 100, 5 * 100), marginSize=40)
    K = np.array([[600, 0, img.shape[1] / 2], [0, 600, img.shape[0] / 2], [0, 0, 1.0]])
    assert board_pose(img, K, np.zeros(5), BOARD["square_m"]) is not None
    for leg in (False, True):  # the 7x10 board (even row count): layout must be found for either pattern
        set_board("lab7x10")
        img = board(squares=(7, 10), legacy=leg).generateImage((7 * 80, 10 * 80), marginSize=40)
        LAYOUT.update(squares=None, legacy=None)
        K = np.array([[600, 0, img.shape[1] / 2], [0, 600, img.shape[0] / 2], [0, 0, 1.0]])
        r = board_pose(img, K, np.zeros(5), BOARD["square_m"])
        assert r is not None and LAYOUT["legacy"] == leg and LAYOUT["squares"] == (7, 10), (leg, LAYOUT, r)
        assert r[1] >= 50, r[1]
    set_board("print7x5")
    print(f"selftest ok: hand-eye error {e:.2f} mm (best {s['best']}), board detection ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("board")
    b.add_argument("--square-mm", type=float, default=None)
    w = sub.add_parser("wrist")
    w.add_argument("--arm", choices=["right", "left"], required=True)
    w.add_argument("--camera", help="realsense:<serial> | zed:<serial>; default: the arm's wrist D405 from duo_config")
    w.add_argument("--square-mm", type=float, default=None, help="measured square size (default: the --board preset)")
    w.add_argument("--resume", action="store_true", help="add views to this arm's latest wrist file (the board must not have moved)")
    s = sub.add_parser("scene")
    s.add_argument("--name", required=True, help="camera name (as in the sim scene, e.g. head)")
    s.add_argument("--camera", required=True)
    s.add_argument("--via", choices=["right", "left"], required=True, help="arm whose wrist solution located the board")
    s.add_argument("--square-mm", type=float, default=None)
    sv = sub.add_parser("solve")
    sv.add_argument("--square-mm", type=float, default=None, help="measured square size: rescales views captured with another")
    sub.add_parser("selftest")
    for p in (b, w, s):
        p.add_argument("--board", choices=list(BOARDS), default="lab7x10",
                       help="lab7x10: the printed 7x10 board, 24.33 mm squares as printed (25.4 designed), DICT_5X5_100 ids 0-34")
    a = ap.parse_args()
    if getattr(a, "board", None):
        set_board(a.board)
        if a.square_mm is None:
            a.square_mm = BOARD["square_m"] * 1e3
    {"board": cmd_board, "wrist": cmd_wrist, "scene": cmd_scene, "solve": cmd_solve, "selftest": lambda _: selftest()}[a.cmd](a)


if __name__ == "__main__":
    main()
