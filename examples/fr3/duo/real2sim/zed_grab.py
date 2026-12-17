"""One rectified ZED Mini frame (left/right RGB, left-aligned metric depth, left intrinsics).

Runs under the system python (/usr/bin/python3 has pyzed 5.6; the rcs env does not). Read-only.
Usage: /usr/bin/python3 zed_grab.py <out_dir>
"""

import json
import sys
from pathlib import Path

import numpy as np
import pyzed.sl as sl
from PIL import Image


def main(out: Path, warmup: int = 30) -> int:
    devs = sl.Camera.get_device_list()
    if not devs or all(d.camera_state != sl.CAMERA_STATE.AVAILABLE for d in devs):
        states = [(d.serial_number, str(d.camera_state)) for d in devs]
        print(f"no available ZED (devices: {states}); USB-C cable flipped / not on USB 3?", file=sys.stderr)
        return 1
    cam = sl.Camera()
    init = sl.InitParameters()
    init.camera_resolution = sl.RESOLUTION.HD720
    init.depth_mode = sl.DEPTH_MODE.NEURAL
    init.coordinate_units = sl.UNIT.METER
    init.depth_minimum_distance = 0.15
    err = cam.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"open failed: {err}", file=sys.stderr)
        return 1
    rt = sl.RuntimeParameters()
    for _ in range(warmup):
        cam.grab(rt)
    if cam.grab(rt) != sl.ERROR_CODE.SUCCESS:
        print("grab failed", file=sys.stderr)
        return 1
    left, right, depth = sl.Mat(), sl.Mat(), sl.Mat()
    cam.retrieve_image(left, sl.VIEW.LEFT)
    cam.retrieve_image(right, sl.VIEW.RIGHT)
    cam.retrieve_measure(depth, sl.MEASURE.DEPTH)
    for name, m in (("head", left), ("head_right", right)):
        bgra = m.get_data()
        Image.fromarray(bgra[:, :, [2, 1, 0]].copy()).save(out / f"{name}.png")
    d = np.nan_to_num(depth.get_data().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    Image.fromarray(np.clip(d * 1000, 0, 65535).astype(np.uint16)).save(out / "head_depth_mm.png")
    info = cam.get_camera_information()
    calib = info.camera_configuration.calibration_parameters
    lc = calib.left_cam
    meta = {"serial": int(info.serial_number), "model": str(info.camera_model),
            "width": int(d.shape[1]), "height": int(d.shape[0]),
            "fx": lc.fx, "fy": lc.fy, "cx": lc.cx, "cy": lc.cy, "dist": [0.0] * 5,
            "baseline_m": calib.get_camera_baseline(), "rectified": True, "depth": "NEURAL, left-aligned"}
    (out / "head_zed.json").write_text(json.dumps(meta, indent=1))
    cam.close()
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
