"""Head camera (ZED Mini) extrinsics from one capture, through the ChArUco board lying on the desk.

Nothing moves. Each wrist D405 is hand-eye calibrated (matching/calib_cam.py), so where a wrist camera sees
the board: T_world_board = T_world_wrist @ T_wrist_board, and the head follows as
T_world_head = T_world_board @ inv(T_head_board). Every wrist view gives one estimate; their spread and the
board's offset from the fingertip-touched desk plane are the consistency checks.

    python calib_head.py inputs/<stamp> [inputs/<stamp2> ...] [--use right_wrist,left_wrist]
        -> head_calib.json (scene.py uses it). Several captures with the board moved (head and arms still) are
        fitted jointly.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "matching"))
sys.path.insert(0, str(HERE))
import calib_cam  # noqa: E402  (board definition + detection)
import scene  # noqa: E402

OUT = HERE / "head_calib.json"


def rot_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


UPSCALE = 3  # the head sees the board at ~0.8 m and steeply: markers are ~15 px, too small for the default detector


def board_pose(inputs: Path, cm: dict, upscale: int = 1):
    """T_cam_board, corners, reprojection rms [px of the original image]. Images are undistorted (dist 0)."""
    import cv2
    gray = cv2.cvtColor(cv2.imread(str(inputs / cm["image"])), cv2.COLOR_BGR2GRAY)
    s = upscale
    if s > 1:
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    K = np.array([[cm["fx"] * s, 0, (cm["cx"] + 0.5) * s - 0.5], [0, cm["fy"] * s, (cm["cy"] + 0.5) * s - 0.5], [0, 0, 1.0]])
    dp = cv2.aruco.DetectorParameters()
    dp.adaptiveThreshWinSizeMin, dp.adaptiveThreshWinSizeMax, dp.adaptiveThreshWinSizeStep = 3, 53, 4
    dp.minMarkerPerimeterRate, dp.polygonalApproxAccuracyRate = 0.01, 0.05
    dp.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    dp.perspectiveRemovePixelPerCell, dp.errorCorrectionRate = 8, 0.8
    best = None
    for sq in (calib_cam.BOARD["squares"], calib_cam.BOARD["squares"][::-1]):
        for leg in (False, True):
            b = calib_cam.board(calib_cam.BOARD["square_m"], sq, leg)
            corners, ids, _, _ = cv2.aruco.CharucoDetector(b, cv2.aruco.CharucoParameters(), dp).detectBoard(gray)
            if ids is None or len(ids) < 8:
                continue
            obj, imgp = b.matchImagePoints(corners, ids)
            ok, rvec, tvec = cv2.solvePnP(obj, imgp, K, np.zeros(5), flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue
            proj, _ = cv2.projectPoints(obj, rvec, tvec, K, np.zeros(5))
            err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - imgp.reshape(-1, 2)) ** 2, 1)))) / s
            if err < 1.0 and (best is None or len(ids) > best[1]):
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
                uv = (imgp.reshape(-1, 2) + 0.5) / s - 0.5
                best = (T, len(ids), err, obj.reshape(-1, 3), uv)
    return best


BOARD_THICKNESS = 0.001  # m: printed sheet on the desk (board origin height above the touched plane)


def snap_to_plane(T_w_board: np.ndarray, plane: dict, thickness: float = BOARD_THICKNESS) -> np.ndarray:
    """The board lies flat on the desk: take its normal and height from the touched plane (fingertips, ~1 mm)
    instead of from one camera view (~1 deg, which the 0.8 m lever to the head turns into ~15 mm); keep the
    in-plane position and yaw from the view."""
    n = np.array(plane["normal_world"])
    z = T_w_board[:3, 2]
    if z @ n < 0:
        n = -n  # the board's z may point into the desk
    v = np.cross(z, n)
    s, c = np.linalg.norm(v), float(z @ n)
    R = np.eye(3)
    if s > 1e-12:
        k = v / s
        Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + s * Kx + (1 - c) * Kx @ Kx  # rotates z onto n
    out = T_w_board.copy()
    out[:3, :3] = R @ T_w_board[:3, :3]
    p0 = np.array(plane["point_world"])
    nn = np.array(plane["normal_world"])
    p = T_w_board[:3, 3]
    out[:3, 3] = p - ((p - p0) @ nn - thickness) * nn
    return out


def depth_check(inputs: Path, cm: dict, T: np.ndarray, plane: dict) -> dict:
    """Independent check: with the right extrinsics the ZED's (metric) depth should lie on the touched plane
    with scale ~1 and no tilt."""
    import depth_calib
    c = dict(cm, T_world_cam_cv=T.tolist())
    f = depth_calib.fit(depth_calib.load_depth(inputs / cm["depth"]), depth_calib.plane_depth(c, plane), c)
    return {"plane_residual_mm": f["plane_residual_before_mm"], "scale": round(f["a"], 4), "tilt_x": round(f["b"], 4), "tilt_y": round(f["c"], 4)}


def _rodrigues(w: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def refine(T0: np.ndarray, X_world: np.ndarray, uv: np.ndarray, cm: dict, P_cam: np.ndarray, plane: dict,
           sigma_px: float = 0.7, sigma_plane: float = 0.003, plane_weight_pts: int = 200) -> tuple[np.ndarray, dict]:
    """Head pose (world <- cam) fitting (a) the board corners X_world seen at pixels uv and (b) the ZED desk
    points P_cam lying on the touched plane, with a free depth scale. Gauss-Newton, numerical Jacobian.
    The plane term counts as plane_weight_pts independent points (the ZED depth error is spatially correlated)."""
    p0, n = np.array(plane["point_world"]), np.array(plane["normal_world"])
    K = np.array([[cm["fx"], 0, cm["cx"]], [0, cm["fy"], cm["cy"]], [0, 0, 1.0]])
    wp = np.sqrt(plane_weight_pts / len(P_cam))

    def pose(x):
        T = T0.copy()
        T[:3, :3] = _rodrigues(x[:3]) @ T0[:3, :3]
        T[:3, 3] = T0[:3, 3] + x[3:6]
        return T

    def res(x):
        T = pose(x)
        Ti = np.linalg.inv(T)
        Xc = X_world @ Ti[:3, :3].T + Ti[:3, 3]
        proj = Xc @ K.T
        r1 = ((proj[:, :2] / proj[:, 2:3]) - uv).ravel() / sigma_px
        Pw = (P_cam * (1 + x[6])) @ T[:3, :3].T + T[:3, 3]
        r2 = ((Pw - p0) @ n) / sigma_plane * wp
        return np.concatenate([r1, r2])

    x = np.zeros(7)
    for _ in range(20):
        r = res(x)
        J = np.stack([(res(x + e) - r) / 1e-6 for e in np.eye(7) * 1e-6], 1)
        dx = np.linalg.lstsq(J, -r, rcond=None)[0]
        x += dx
        if np.linalg.norm(dx) < 1e-9:
            break
    T = pose(x)
    m = len(uv) * 2
    r = res(x)
    return T, {"reprojection_rms_px": round(float(np.sqrt(np.mean((r[:m] * sigma_px) ** 2))), 3),
               "plane_rms_mm": round(float(np.sqrt(np.mean((r[m:] * sigma_plane / wp) ** 2))) * 1e3, 2),
               "depth_scale": round(1 + float(x[6]), 4)}


def board_corners_world(T_w_board: np.ndarray, obj: np.ndarray) -> np.ndarray:
    return obj @ T_w_board[:3, :3].T + T_w_board[:3, 3]


def zed_desk_points(inputs: Path, cm: dict, T: np.ndarray, plane: dict, near: float = 0.03, step: int = 4) -> np.ndarray:
    """ZED points (camera frame) that lie within <near> of the touched plane under pose T."""
    import depth_calib
    d = depth_calib.load_depth(inputs / cm["depth"])
    x, y = depth_calib.pixel_rays(cm)
    zp = depth_calib.plane_depth(dict(cm, T_world_cam_cv=T.tolist()), plane)
    m = (d > 0.1) & (np.abs(d - zp) < near)
    m[::step, :] &= True
    sel = np.zeros_like(m)
    sel[::step, ::step] = True
    m &= sel
    return np.stack([x[m] * d[m], y[m] * d[m], d[m]], -1)


def mean_pose(Ts: list[np.ndarray]) -> np.ndarray:
    T = np.mean(Ts, 0)
    U, _, Vt = np.linalg.svd(T[:3, :3])
    T[:3, :3] = U @ Vt
    T[3] = [0, 0, 0, 1]
    return T


def one_capture(inputs: Path, use: list[str]) -> dict:
    """Board-based head estimates of one capture (one per wrist view) + what the joint fit needs."""
    meta = json.loads((inputs / "meta.json").read_text())
    cams, plane = meta["cameras"], meta.get("table_plane")
    head = board_pose(inputs, cams["head"], upscale=UPSCALE)
    if head is None:
        raise SystemExit(f"{inputs}: board not found in the head image")
    T_head_board, n_head, e_head, obj_head, uv_head = head
    print(f"{inputs.name} head: {n_head} board corners, reprojection {e_head:.2f} px")
    est, rep = {}, {"head_corners": n_head, "head_reprojection_px": round(e_head, 3), "via": {}}
    for w in use:
        r = board_pose(inputs, cams[w])
        if r is None:
            print(f"  {w}: board not found")
            continue
        T_w_board = np.array(cams[w]["T_world_cam_cv"]) @ r[0]
        T_w_board_snapped = snap_to_plane(T_w_board, plane) if plane else T_w_board
        est[w] = T_w_board_snapped @ np.linalg.inv(T_head_board)
        info = {"corners": r[1], "reprojection_px": round(r[2], 3), "T_world_board_view": T_w_board.tolist(),
                "T_world_board": T_w_board_snapped.tolist(), "T_world_head_cv": est[w].tolist(),
                "head_unsnapped_cv": (T_w_board @ np.linalg.inv(T_head_board)).tolist()}
        if plane:  # the board lies on the desk: its normal and its origin height vs the touched plane
            n = np.array(plane["normal_world"])
            info["board_height_above_plane_mm"] = round(float((T_w_board[:3, 3] - plane["point_world"]) @ n) * 1e3, 1)
            info["board_normal_vs_plane_deg"] = round(float(np.degrees(np.arccos(abs(T_w_board[:3, 2] @ n)))), 2)
        rep["via"][w] = info
        print(f"  {w}: {r[1]} corners ({r[2]:.2f} px); board {info.get('board_height_above_plane_mm')} mm above the "
              f"touched plane, normal {info.get('board_normal_vs_plane_deg')} deg off it")
    if not est:
        raise SystemExit(f"{inputs}: no wrist view sees the board")
    if len(est) == 2:
        for key, (A, B) in {"right_vs_left_unsnapped": [np.array(rep["via"][w]["head_unsnapped_cv"]) for w in ("right_wrist", "left_wrist")],
                            "right_vs_left": (est["right_wrist"], est["left_wrist"])}.items():
            d = np.linalg.inv(A) @ B
            rep[key] = {"mm": round(float(np.linalg.norm(d[:3, 3])) * 1e3, 1), "deg": round(rot_deg(d[:3, :3]), 2)}
            print(f"  head pose via right vs via left ({key}): {rep[key]['mm']} mm, {rep[key]['deg']} deg")
    Xw = np.mean([board_corners_world(np.array(rep["via"][w]["T_world_board"]), obj_head) for w in est], 0)
    return {"inputs": inputs, "cams": cams, "plane": plane, "est": est, "rep": rep, "X": Xw, "uv": uv_head,
            "board_only": mean_pose(list(est.values()))}


def diff(A: np.ndarray, B: np.ndarray) -> dict:
    d = np.linalg.inv(A) @ B
    return {"mm": round(float(np.linalg.norm(d[:3, 3])) * 1e3, 1), "deg": round(rot_deg(d[:3, :3]), 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", type=Path, nargs="+", help="captures with the board at different places (head fixed)")
    ap.add_argument("--use", default="right_wrist,left_wrist", help="wrist views to chain through")
    a = ap.parse_args()
    caps = [one_capture(p, a.use.split(",")) for p in a.inputs]
    rep = {"inputs": [str(c["inputs"].resolve()) for c in caps], "stamp": time.strftime("%Y-%m-%d %H:%M:%S"),
           "board": calib_cam.BOARD.get("name", "lab7x10"), "captures": {c["inputs"].name: c["rep"] for c in caps}}
    T_board_only = mean_pose([T for c in caps for T in c["est"].values()])
    if len(caps) > 1:
        rep["placements_spread"] = {c["inputs"].name: diff(T_board_only, c["board_only"]) for c in caps}
        print(f"board-only head pose per placement vs their mean: {rep['placements_spread']}")
    T = T_board_only
    plane = caps[0]["plane"]
    head_cm = caps[0]["cams"]["head"]
    if plane and head_cm.get("depth"):
        # joint fit over all placements: board corners (world, averaged over the wrist chains) + ZED desk points
        X = np.concatenate([c["X"] for c in caps])
        uv = np.concatenate([c["uv"] for c in caps])
        P = np.concatenate([zed_desk_points(c["inputs"], c["cams"]["head"], T_board_only, plane) for c in caps])
        T, info = refine(T_board_only, X, uv, head_cm, P, plane, plane_weight_pts=200 * len(caps))
        info.update(n_corners=len(uv), n_plane_points=len(P), vs_board_only=diff(T_board_only, T))
        rep["refine"] = info
        rep["T_world_head_cv_board_only"] = T_board_only.tolist()
        print(f"joint fit with ZED desk depth: {info}")
        rep["depth_check"] = {}
        for c in caps:
            rep["depth_check"][c["inputs"].name] = {"calibrated": depth_check(c["inputs"], c["cams"]["head"], T, plane)}
            v = rep["depth_check"][c["inputs"].name]["calibrated"]
            print(f"{c['inputs'].name}: ZED depth vs touched plane with the fitted pose: residual "
                  f"{v['plane_residual_mm']['median']:+.1f} mm (mad {v['plane_residual_mm']['mad']}), scale {v['scale']}, "
                  f"tilt {v['tilt_x']:+.4f} {v['tilt_y']:+.4f}")
    if OUT.exists():
        prev = np.array(json.loads(OUT.read_text())["T_world_head_cv"])
        rep["vs_previous"] = diff(prev, T)
        print(f"vs the previous head_calib.json: {rep['vs_previous']}")
    rep["T_world_head_cv"] = T.tolist()
    rep["note"] = "head camera = ZED Mini left rectified camera, OpenCV convention, RCS duo world frame"
    OUT.write_text(json.dumps(rep, indent=1))
    print(f"world position {np.round(T[:3, 3], 4)} -> {OUT}")


if __name__ == "__main__":
    main()
