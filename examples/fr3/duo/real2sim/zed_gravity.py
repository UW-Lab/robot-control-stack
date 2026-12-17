"""Gravity direction from the ZED Mini's IMU (system python3 + pyzed). Nothing moves.

Averages the accelerometer over N samples while the camera is still and prints, as JSON, the mean specific
force in the ZED's left camera frame (OpenCV convention: x right, y down, z forward) and its spread.
At rest the accelerometer measures -gravity (the reaction), so gravity points along -mean.

    /usr/bin/python3 zed_gravity.py [N]
"""
import json
import sys
import time

import numpy as np
import pyzed.sl as sl

n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
cam = sl.Camera()
p = sl.InitParameters()
p.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE  # x right, y down, z forward (OpenCV)
p.coordinate_units = sl.UNIT.METER
p.depth_mode = sl.DEPTH_MODE.NONE
err = cam.open(p)
if err != sl.ERROR_CODE.SUCCESS:
    sys.exit(f"ZED open failed: {err}")
sd = sl.SensorsData()
acc = []
t0 = time.time()
while len(acc) < n and time.time() - t0 < 30:
    if cam.get_sensors_data(sd, sl.TIME_REFERENCE.CURRENT) == sl.ERROR_CODE.SUCCESS:
        a = sd.get_imu_data().get_linear_acceleration()
        acc.append(list(a))
    time.sleep(0.005)
cfg = cam.get_camera_information().sensors_configuration
T = cfg.camera_imu_transform  # IMU pose in the left camera frame
R = np.array(T.get_rotation_matrix().r)
cam.close()
A = np.array(acc)
print(json.dumps({"n": len(A), "mean_specific_force": A.mean(0).tolist(), "std": A.std(0).tolist(),
                  "camera_imu_rotation": R.tolist(),
                  "note": "linear acceleration reported in the camera frame (IMAGE coordinates)"}))
