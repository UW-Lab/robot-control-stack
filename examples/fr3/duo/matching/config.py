"""The ONE frozen configuration for FR3 real-to-sim controller matching (§1 of the plan).

Every matching script (hold, kinematics check, trajectory replay) builds its real and sim backends
from here, and every log stores `run_metadata()`, so later OSC / Isaac runs compare against exactly
this setup. Change a value here only together with a new CONFIG_VERSION, and never mix logs of
different versions in one comparison.
"""

from __future__ import annotations

import hashlib
import os
import platform
import resource
import subprocess
from pathlib import Path

import numpy as np
import rcs

CONFIG_VERSION = "jsc-20hz-v1"

# --- control (both backends)
CONTROL_MODE = "JOINTS"  # absolute joint targets, ControlMode.JOINTS semantics
FREQ = 20  # Hz: env step rate on both sides, = real policy_rate
DT = 1.0 / FREQ

# --- real FR3 (RCS joint impedance controller, Franka.cpp joint_controller())
REAL = {
    "async_control": True,
    "policy_rate": FREQ,
    "blocking_move_on_start": False,
    # RCS defaults (deoxys joint impedance), not changed for matching
    "kp": [100.0, 100.0, 100.0, 100.0, 75.0, 150.0, 50.0],
    "kd": [20.0, 20.0, 20.0, 20.0, 7.5, 15.0, 5.0],
    "torque_limit": [87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0],
    "allow_high_collision": False,
    # no PREEMPT_RT kernel (decision 2026-12-10); SCHED_FIFO via rtprio limits, run from `sudo -iu xxl`
    "ignore_realtime": True,
}
# --- OSC matching (osc_sysid_plan.md §2): RCS Franka::osc on the real arm, its port (osc.py) in sim.
# Logs carry OSC_CONFIG_VERSION instead of CONFIG_VERSION; never mix the two in one comparison.
# v1 (until 2026-12-15): nullspace_kp 1, no nullspace damping. v2: kp 10, kd 2 sqrt(10) (ns_sweep.py,
# osc_sysid_plan.md §2.6). v3 (2026-12-16): same gains, nullspace target = the joint posture at each OSC
# start instead of the duo home (at task bases far from home, the home target drifted the posture 0.4-0.5 rad
# per run). Logs carry their own settings (backend_cfg.osc); replays use them (osc.ocfg_from_meta).
OSC_CONFIG_VERSION = "osc-20hz-v3"
OSC = {
    "async_control": True,
    "policy_rate": FREQ,
    "blocking_move_on_start": False,
    "kp_p": [150.0, 150.0, 150.0],  # RCS defaults (deoxys)
    "kp_r": 250.0,
    "nullspace_q_mode": "osc_start",  # q at each OSC start (v3); "fixed" = FrankaDuoEnv's duo home (v1, v2)
    "nullspace_kp": 10.0,
    "nullspace_kd": 2.0 * 10.0 ** 0.5,  # needs rcs_fr3 with FrankaConfig.nullspace_kd
    "tcp_offset": "identity",  # control and log the flange; the Robotiq TCP is not calibrated
    "torque_limit": REAL["torque_limit"],
    "allow_high_collision": False,
    "ignore_realtime": True,
    # transfers between poses run on the joint controller (REAL), then the OSC starts fresh at the current pose
}
# Desk settings the real gravity compensation depends on (entered 2026-12-10, right arm)
DESK = {
    "payload_mass_kg": 1.204,
    "payload_com_m": [0.0149, 0.0002, 0.0423],
    "payload_inertia_kgm2": {"Ixx": 0.00108, "Iyy": 0.00158, "Izz": 0.00141, "Ixz": -0.00021},
    "F_T_EE": "identity",
    "mount_rpy_rad": {
        "right": {"roll": 0.8936085770210968, "pitch": -0.17453292519943295, "yaw": 0.4642575810304917},
        "left": {"roll": -0.8936085770210968, "pitch": -0.17453292519943295, "yaw": -0.4642575810304917},
    },
}

# --- sim (EmptyWorldFR3Duo + sim_env.make_sim_env): async, 20 Hz, no realtime, headless, gravcomp on,
# Robotiq + D405 mount attached, MJCF actuator gains unless a fit overrides them
SIM = {"frequency": FREQ, "add_gravcomp": True, "realtime": False, "timestep_s": 0.002}

# --- not used in matching runs
NOT_USED = ["gripper commands (gripper physically mounted, held open)", "cameras", "the other arm (held at home)"]

# --- safety (all real motion)
MAX_JOINT_SPEED = 0.15  # rad/s for transfers between poses
START_TOL = 0.1  # rad, arm must start this close to its home pose
MAX_TRACK_ERR = 0.15  # rad, watchdog
MAX_DQ = 0.5  # rad/s, watchdog (raise per trajectory only with a reason)
MIN_CLEARANCE_M = 0.05  # sim-checked, to the mount and the other arm at home
LIMIT_MARGIN = 0.15  # rad from the controller's hardcoded limits
# hardcoded in Franka.cpp joint_controller(): torque is zeroed within 0.1 rad of these
CTRL_Q_MAX = np.array([2.8978, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
CTRL_Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])

ARMS = ("left", "right")
# joints 1, 3, 5, 7 flip sign between the mirrored duo arms
MIRROR = np.array([-1, 1, -1, 1, -1, 1, -1])
HERE = Path(__file__).resolve().parent


def q_home(arm: str) -> np.ndarray:
    return np.asarray(rcs.HOME_POSITIONS[f"FR3_DUO_{arm.upper()}"], dtype=float)


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    return r.stdout.strip()


def run_metadata(arm: str, backend: str, controller: str = "jsc") -> dict:
    """Everything needed to tell whether two logs ran under the same configuration."""
    rcs_repo = Path(rcs.__file__).resolve().parents[2]
    diff = _git(rcs_repo, "diff", "HEAD")
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in sorted(HERE.glob("*.py"))}
    meta = {
        "config_version": OSC_CONFIG_VERSION if controller == "osc" else CONFIG_VERSION,
        "arm": arm,
        "backend": backend,
        "control_mode": "CARTESIAN (flange pose, base frame)" if controller == "osc" else CONTROL_MODE,
        "osc": OSC if controller == "osc" else None,
        "freq": FREQ,
        "real": REAL if backend == "real" else None,
        "desk": DESK if backend == "real" else None,
        "sim": SIM if backend == "sim" else None,
        "rcs_version": getattr(rcs, "__version__", "?"),
        "rcs_commit": _git(rcs_repo, "rev-parse", "HEAD"),
        "rcs_dirty_files": _git(rcs_repo, "status", "--porcelain", "--untracked-files=no").splitlines(),
        "rcs_diff_sha256": hashlib.sha256(diff.encode()).hexdigest()[:12] if diff else None,
        "matching_code_sha256": code,
        "host": platform.node(),
        "kernel": platform.release(),
        "rlimit_rtprio": resource.getrlimit(resource.RLIMIT_RTPRIO)[0],
        "pid": os.getpid(),
    }
    return meta


def fr3_dq_limits(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Position-dependent FR3 joint velocity limits (lower, upper) [rad/s], as libfranka's
    computeLower/UpperLimitsJointVelocity (franka/rate_limiting.h, FR3 control parameters docs).
    The robot raises joint_velocity_violation outside them; tolerance (< 0.01 rad/s) left out."""
    q = np.asarray(q, dtype=float)
    vmax = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])
    off = np.array([0.30, 0.20, 0.20, 0.30, 0.35, 0.35, 0.35])
    k = np.array([12.0, 5.17, 7.00, 8.00, 34.0, 11.0, 34.0])
    q_up = np.array([2.75010, 1.79180, 2.90650, -0.1458, 2.81010, 4.52050, 3.01960])
    q_lo = np.array([-2.75010, -1.79180, -2.90650, -3.04810, -2.81010, 0.54092, -3.01960])
    upper = np.minimum(vmax, np.maximum(0.0, -off + np.sqrt(np.maximum(0.0, k * (q_up - q)))))
    lower = np.maximum(-vmax, np.minimum(0.0, off - np.sqrt(np.maximum(0.0, k * (q - q_lo)))))
    return lower, upper


def dq_limit_ratio(q: np.ndarray, dq: np.ndarray) -> np.ndarray:
    """|dq| as a fraction of the position-dependent limit in the direction of motion (rows x 7)."""
    lower, upper = fr3_dq_limits(q)
    return np.where(dq >= 0, dq / np.maximum(upper, 1e-6), dq / np.minimum(lower, -1e-6))
