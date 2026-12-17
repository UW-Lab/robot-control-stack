"""Freeze one real observation of the duo workspace for real2sim: nothing on the robot moves.

Writes <out>/ with
  head.png (+ head_right.png, head_depth_mm.png)    ZED Mini, rectified (skipped if the ZED is unavailable)
  left_wrist.png / right_wrist.png                  D405 colour, undistorted to the pinhole K in meta.json
  left_wrist_raw.png / right_wrist_raw.png          D405 colour as captured
  left_wrist_depth_mm.png / right_wrist_depth_mm.png  D405 depth aligned to the colour image, uint16 mm
  meta.json   joint positions, intrinsics, camera extrinsics (world <- camera, OpenCV convention), table plane

Joint positions are read with one libfranka readOnce per arm (no motion, no control). Camera extrinsics
are the sim's at that q: calibrated arm bases, hand-eye calibrated wrist cameras, CAD head camera.

    python capture.py [--out inputs/<stamp>] [--no-robot] [--no-zed]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scene  # noqa: E402

W, H = 1280, 720


DEPTH_FRAMES = 30  # median over this many frames
DEPTH_MIN_VALID = 0.8  # a pixel needs a depth in this fraction of the frames
DEPTH_MAX_STD = 0.025  # m: and a frame-to-frame std below this (the median's error is ~std/sqrt(frames))
# Default preset: at ~0.6 m over the desk the D405 jitters ~13 mm per frame; High Accuracy leaves only ~15 %
# of the pixels, so coverage comes from the default preset and precision from the median.
DEPTH_PRESET = "default"


def _sensor_options(sensor) -> dict:
    import pyrealsense2 as rs
    out = {}
    for o in sensor.get_supported_options():
        if sensor.is_option_read_only(o):
            continue
        try:
            out[o] = sensor.get_option(o)
        except RuntimeError:
            pass
    return out


def _restore_options(sensor, opts: dict):
    # the preset first (it overwrites the rest), then every option back to its old value
    import pyrealsense2 as rs
    order = sorted(opts, key=lambda o: o != rs.option.visual_preset)
    for o in order:
        try:
            sensor.set_option(o, opts[o])
        except RuntimeError:
            pass


def grab_d405_retry(serial: str) -> dict:
    """grab_d405, and once more after a hardware reset of that D405 if frames stop arriving (the wrist D405s
    occasionally hang with "Frame didn't arrive within 5000"; a reset clears it)."""
    try:
        return grab_d405(serial)
    except RuntimeError as e:
        if "didn't arrive" not in str(e):
            raise
        import pyrealsense2 as rs
        print(f"  D405 {serial}: {e}; hardware reset and retry", flush=True)
        for dev in rs.context().query_devices():
            if dev.get_info(rs.camera_info.serial_number) == serial:
                dev.hardware_reset()
        time.sleep(8)
        return grab_d405(serial)


def grab_d405(serial: str, warmup: int = 30, frames: int = DEPTH_FRAMES) -> dict:
    """Colour + depth of one D405. Depth: median of <frames> aligned frames (DEPTH_PRESET), pixels that are
    often invalid or unstable over time set invalid. The depth sensor's options are
    restored afterwards (they persist on the device and RCS would inherit them)."""
    import cv2
    import pyrealsense2 as rs

    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, W, H, rs.format.rgb8, 30)
    cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, 30)
    prof = pipe.start(cfg)
    sensor = prof.get_device().first_depth_sensor()
    saved = _sensor_options(sensor)
    try:
        scale = sensor.get_depth_scale()
        sensor.set_option(rs.option.visual_preset, int(getattr(rs.rs400_visual_preset, DEPTH_PRESET)))
        align = rs.align(rs.stream.color)
        for _ in range(warmup):
            pipe.wait_for_frames()
        stack, color, i = [], None, None
        for _ in range(frames):
            fs = align.process(pipe.wait_for_frames())
            stack.append(np.asanyarray(fs.get_depth_frame().get_data()).copy())
            if color is None:
                color = np.asanyarray(fs.get_color_frame().get_data()).copy()
                i = fs.get_color_frame().profile.as_video_stream_profile().get_intrinsics()
    finally:
        _restore_options(sensor, saved)
        pipe.stop()
    d = np.stack(stack).astype(np.float64) * scale
    d[d == 0] = np.nan
    n_ok = np.sum(np.isfinite(d), axis=0)
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        med, std = np.nanmedian(d, axis=0), np.nanstd(d, axis=0)
    good = (n_ok >= DEPTH_MIN_VALID * frames) & (std < DEPTH_MAX_STD)
    depth = np.where(good, med, 0.0)
    K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1.0]])
    dist = np.array(i.coeffs, float)
    und = cv2.undistort(color, K, dist)
    # depth is left distorted-aligned; undistort it with nearest so depths are not blended across edges
    m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, K, (W, H), cv2.CV_32FC1)
    depth_und = cv2.remap(depth.astype(np.float32), m1, m2, cv2.INTER_NEAREST)
    std_und = cv2.remap(np.nan_to_num(std, nan=0).astype(np.float32), m1, m2, cv2.INTER_NEAREST)
    return {"raw": color, "rgb": und, "depth_m": depth_und, "depth_std_m": std_und, "K": K, "dist": dist,
            "depth_scale": scale, "depth_valid_fraction": float(good.mean())}


def read_q() -> dict[str, list[float]]:
    sys.path.insert(0, str(scene.DUO))
    from duo_config import LabFrankaDuoEnv
    from rcs_fr3._core import hw

    q = {}
    for arm, ip in (("left", LabFrankaDuoEnv.left_ip), ("right", LabFrankaDuoEnv.right_ip)):
        robot = hw.Franka(hw.FR3Config(ip=ip, ignore_realtime=LabFrankaDuoEnv.ignore_realtime))
        q[arm] = [float(v) for v in robot.get_state().robot_state.q]
    return q


def refresh_extrinsics(inputs: Path):
    """Recompute the camera extrinsics of an existing capture from the current calibrations (same q), then
    refit the depth corrections."""
    import depth_calib
    meta = json.loads((inputs / "meta.json").read_text())
    intr = {c: {k: v[k] for k in ("width", "height", "fx", "fy", "cx", "cy")} for c, v in meta["cameras"].items() if "fx" in v}
    model, data = scene.build(q=meta["q"], intrinsics=intr, gripper_closure=meta.get("gripper_closure"))
    for cam in scene.CAMERAS:
        meta["cameras"][cam]["T_world_cam_cv"] = scene.camera_pose_cv(model, data, cam).tolist()
    meta["cameras"]["head"]["extrinsics_source"] = (
        "calib_head.py (board via the wrist cameras + ZED desk depth)" if scene.load_head_calibration() is not None
        else "RCS CAD (FR3_DUOMOUNT_ZEDMINI_CAMERA), not calibrated")
    (inputs / "meta.json").write_text(json.dumps(meta, indent=1))
    depth_calib.calibrate(inputs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "inputs" / time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--no-robot", action="store_true", help="use the RCS duo home q instead of reading the arms")
    ap.add_argument("--no-zed", action="store_true")
    ap.add_argument("--refresh", type=Path, metavar="INPUTS", help="only recompute extrinsics + depth correction of an existing capture")
    ap.add_argument("--gripper", nargs=2, type=float, metavar=("LEFT", "RIGHT"), default=None,
                    help="gripper closure 0 open .. 1 closed, as seen in the images (the Robotiq state is not read:"
                         " opening the serial port can re-activate and move the fingers)")
    a = ap.parse_args()
    if a.refresh:
        return refresh_extrinsics(a.refresh)
    from PIL import Image

    a.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(scene.DUO))
    from duo_config import LabFrankaDuoEnv

    meta: dict = {"stamp": time.strftime("%Y-%m-%d %H:%M:%S"), "cameras": {}, "notes": []}
    if a.no_robot:
        q = None
        meta["notes"].append("q not read from the robot: RCS duo home assumed")
    else:
        q = read_q()
    intr = {}
    for cam, serial in LabFrankaDuoEnv.wrist_camera_serials.items():
        r = grab_d405_retry(serial)
        Image.fromarray(r["rgb"]).save(a.out / f"{cam}.png")
        Image.fromarray(r["raw"]).save(a.out / f"{cam}_raw.png")
        Image.fromarray(np.clip(r["depth_m"] * 1000, 0, 65535).astype(np.uint16)).save(a.out / f"{cam}_depth_mm.png")
        Image.fromarray(np.clip(r["depth_std_m"] * 1e4, 0, 65535).astype(np.uint16)).save(a.out / f"{cam}_depth_std_0.1mm.png")
        K = r["K"]
        intr[cam] = {"width": W, "height": H, "fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2]}
        meta["cameras"][cam] = {**intr[cam], "serial": serial, "model": "RealSense D405",
                                "dist_raw": r["dist"].tolist(), "image": f"{cam}.png", "depth": f"{cam}_depth_mm.png",
                                "note": "image and depth undistorted to this pinhole K",
                                "depth_processing": f"{DEPTH_PRESET} preset, median of {DEPTH_FRAMES} frames, invalid (0) "
                                                    f"unless valid in {DEPTH_MIN_VALID:.0%} of them with std < {DEPTH_MAX_STD * 1e3:.0f} mm",
                                "depth_valid_fraction": round(r["depth_valid_fraction"], 3)}
        print(f"{cam}: ok, valid depth {r['depth_valid_fraction']:.0%}")
    if not a.no_zed:
        p = subprocess.run(["/usr/bin/python3", str(HERE / "zed_grab.py"), str(a.out)], capture_output=True, text=True)
        if p.returncode == 0:
            z = json.loads((a.out / "head_zed.json").read_text())
            intr["head"] = {k: z[k] for k in ("width", "height", "fx", "fy", "cx", "cy")}
            meta["cameras"]["head"] = {**z, "image": "head.png", "depth": "head_depth_mm.png"}
            print("head: ok")
        else:
            meta["notes"].append(f"ZED Mini head camera not captured: {p.stderr.strip()[-300:]}")
            print(f"head: FAILED {p.stderr.strip()[-300:]}")

    closure = dict(zip(scene.ARMS, a.gripper)) if a.gripper else None
    if closure is None:
        meta["notes"].append("gripper closure unknown: sim grippers open")
    meta["gripper_closure"] = closure
    model, data = scene.build(q=q, intrinsics=intr, gripper_closure=closure)
    if q is None:
        q = {arm: data.qpos[scene.arm_qpos_adr(model, arm)].tolist() for arm in scene.ARMS}
    meta["q"] = q
    for cam in scene.CAMERAS:
        meta["cameras"].setdefault(cam, {"note": "not captured"})
        meta["cameras"][cam]["T_world_cam_cv"] = scene.camera_pose_cv(model, data, cam).tolist()
    meta["cameras"]["head"]["extrinsics_source"] = (
        "calib_head.py (board via the wrist cameras + ZED desk depth)" if scene.load_head_calibration() is not None
        else "RCS CAD (FR3_DUOMOUNT_ZEDMINI_CAMERA), not calibrated")
    for arm in scene.ARMS:
        meta["cameras"][f"{arm}_wrist"]["extrinsics_source"] = "hand-eye calibration (matching/calib_cam.py)"
        meta[f"T_world_flange_{arm}"] = scene.flange_pose(model, data, arm).tolist()
    meta["table_plane"] = scene.load_table_plane()
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    if meta["table_plane"]:
        import depth_calib
        depth_calib.calibrate(a.out)  # adds cameras.<cam>.depth_correction
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
