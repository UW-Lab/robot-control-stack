"""RCS config for the local dual Franka FR3 + Robotiq 2F-85 rig.

Left/right are ego-centric (from the robots' point of view, looking out from the mount).

Usage:
    from duo_config import LabFrankaDuoEnv
    creator = LabFrankaDuoEnv()
    env = creator.create_env(creator.config())
"""

import numpy as np
import rcs
from rcs_fr3.configs import FrankaDuoEnv

# Arm base (link0) poses in the duo mount's shared frame, calibrated on the rig (matching/calib.py, 2026-12-16):
# 7 crosses touched with the closed fingertips by both arms -> right base in left base, residual 4.8 mm rms;
# the table points of both arms then agree to 1.2 mm rms (vs 8-12 mm off with the CAD mount). Only the
# relative pose is measurable, so the LEFT arm keeps RCS's FR3_DUOMOUNT_LEFT_ROBOT and the right arm moves:
# -17.0 / -2.9 / +5.8 mm and 1.41 deg vs FR3_DUOMOUNT_RIGHT_ROBOT (rpy 50.51 / -10.17 / 27.94 deg vs
# 51.2 / -10.0 / 26.6). Desk's mounting for the right arm still says 51.2 / -10 / 26.6.
CALIBRATED_ROBOT_TO_SHARED_BASE = {
    "left": rcs.DEFAULT_TRANSFORMS["FR3_DUOMOUNT_LEFT_ROBOT"],
    "right": rcs.common.Pose(translation=np.array([-0.01696, -0.05306, 0.00575]),
                             quaternion=np.array([0.43171, 0.024823, 0.254206, 0.865095])),
}


def apply_calibrated_mount(cfg):
    """Use the calibrated arm bases in an RCS duo config (real or sim): shared-frame poses, arm-vs-arm
    geometry and, in sim, where the right arm sits in the scene (and so its gravity direction)."""
    cfg.robot_to_shared_base_frame = dict(CALIBRATED_ROBOT_TO_SHARED_BASE)
    return cfg


class LabFrankaDuoEnv(FrankaDuoEnv):
    # Desk: https://192.168.1.12/desk/ (left), https://192.168.1.11/desk/ (right)
    left_ip = "192.168.1.12"
    right_ip = "192.168.1.11"

    # Robotiq 2F-85 serials, mapping confirmed on the rig 2026-12-10 (DAA5HEDG cycled on the left arm).
    # `python -m rcs_robotiq2f85 serials` lists them; ttyUSB order can change between boots,
    # which is why RCS addresses grippers by serial.
    left_gripper_serial_number = "DAA5HEDG"
    right_gripper_serial_number = "DAANTHLK"

    # Wrist D405s (2026-12-16). Names match the sim scene's cameras. Off by default so the sysid runners
    # don't stream cameras; deployment sets use_cameras = True.
    wrist_camera_serials = {"right_wrist": "335122272275", "left_wrist": "335122270697"}
    use_cameras = False

    # This PC runs a non-RT kernel; libfranka refuses to start there unless realtime is ignored.
    # Set to False once a PREEMPT_RT kernel and rtprio limits are set up.
    ignore_realtime = True

    def config(self):
        cfg = super().config()
        for robot_cfg in cfg.robot_cfgs.values():
            robot_cfg.ignore_realtime = self.ignore_realtime
        if self.use_cameras:
            cfg.camera_cfgs = self.camera_cfgs()
        # q_home comes from RCS's FR3_DUO_* defaults; the arm bases are the calibrated ones.
        return apply_calibrated_mount(cfg)

    def camera_cfgs(self):
        from rcs.camera.hw import HardwareCameraCreatorConfig
        return {"realsense": HardwareCameraCreatorConfig(
            camera_type_id="realsense",
            camera_cfgs={name: rcs.common.BaseCameraConfig(identifier=sn, resolution_width=1280,
                                                           resolution_height=720, frame_rate=30)
                         for name, sn in self.wrist_camera_serials.items()})}
