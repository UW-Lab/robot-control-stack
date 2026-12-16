"""RCS config for the local dual Franka FR3 + Robotiq 2F-85 rig.

Left/right are ego-centric (from the robots' point of view, looking out from the mount).

Usage:
    from duo_config import LabFrankaDuoEnv
    creator = LabFrankaDuoEnv()
    env = creator.create_env(creator.config())
"""

from rcs_fr3.configs import FrankaDuoEnv


class LabFrankaDuoEnv(FrankaDuoEnv):
    # Desk: https://192.168.1.12/desk/ (left), https://192.168.1.11/desk/ (right)
    left_ip = "192.168.1.12"
    right_ip = "192.168.1.11"

    # Robotiq 2F-85 serials, mapping confirmed on the rig 2026-12-10 (DAA5HEDG cycled on the left arm).
    # `python -m rcs_robotiq2f85 serials` lists them; ttyUSB order can change between boots,
    # which is why RCS addresses grippers by serial.
    left_gripper_serial_number = "DAA5HEDG"
    right_gripper_serial_number = "DAANTHLK"

    # This PC runs a non-RT kernel; libfranka refuses to start there unless realtime is ignored.
    # Set to False once a PREEMPT_RT kernel and rtprio limits are set up.
    ignore_realtime = True

    def config(self):
        cfg = super().config()
        for robot_cfg in cfg.robot_cfgs.values():
            robot_cfg.ignore_realtime = self.ignore_realtime
        # NOTE: cfg.robot_to_shared_base_frame and the q_home poses come from RCS's
        # FR3_DUOMOUNT_* / FR3_DUO_* defaults; check them against the physical mount.
        return cfg
