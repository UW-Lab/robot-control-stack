"""Make the MuJoCo Robotiq 2F-85 behave like the real one (osc_sysid_plan.md §9.2). Sim only.

Real right gripper (matching/gripper_test.py, 2026-12-16, speed 100 mm/s, force 50 N): ~70 ms dead time,
then a rate-limited move at ~100 mm/s (full stroke settles in 0.87 s), landing on the commanded width.
RCS's sim gripper is a soft position servo (kp 100, kv 10: every move ~0.22 s regardless of distance) and
its width map is off (min_joint_width 1.0 while the pads touch at driver angle 0.824, so "closed" reads
0.177 and every commanded width lands too wide).

Grip force: apply_gripper_force(model or env) caps the finger actuator so a grasp squeezes with ~50 N per pad
like the real gripper (uncapped, the sim squeezes 130-460 N). Part of make_realistic_gripper.

Three parts, all needed:
  apply_gripper_width_map(cfg)   config, before create_env: normalized width = pad gap / 85 mm at both ends
                                 (the pad gap is linear in the driver angle to within 3 mm in between)
  apply_gripper_servo(env)       after create_env: stiffer servo (kp 1000, kv 32) that tracks the ramp
  GripperShaperWrapper(env)      outermost gym wrapper: holds each arm's gripper command for DELAY_TICKS
                                 policy ticks, then ramps the target at MAX_SPEED_MM_S (randomize ~95-110 mm/s and 1-2 ticks of delay in training:
                                 the real arms differ by 7 % in speed and the dead time ranges 56-121 ms)
With all three, at 20 Hz (gripper_test.py sim --realistic vs real): dead time 56-58 ms (real 56-121), full
close 10-90 % 0.67 s / settled 0.91 s (real right 0.66 / 0.87, left 0.69 / 0.94), 1->0.5 0.34 / 0.50 s (real
0.32-0.35 / 0.46-0.49), final widths within 0.01.

The env must use continuous gripper actions (wrapper_cfg.binary_gripper=False, the duo sim default): a
binary policy still sends 0/1, the shaper produces the intermediate targets. Not for the real robot: the
real gripper does all of this itself.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

# measured on the sim scene (gripperright_*_pad1 geoms vs the driver joint and actuator ctrl)
OPEN_GAP_MM = 85.0  # real fully-open opening = normalized width 1
CTRL_OPEN, CTRL_CLOSED = 5.7, 255.0  # actuator ctrl at an 85 mm pad gap / pads touching
Q_OPEN, Q_CLOSED = 0.0213, 0.824  # driver joint angle at the same two points
SERVO_KP, SERVO_KV = 1000.0, 32.0  # RCS / menagerie default 100, 10
DELAY_TICKS = 1  # at 20 Hz: 50 ms, plus ~5 ms servo start = 54 ms
MAX_SPEED_MM_S = 100.0  # the configured speed; measured full strokes: right 103, left 96 mm/s (10-90 %)
_MENAGERIE_GAIN_PER_KP = 0.3137255 / 100.0  # gainprm[0] / kp in the MJCF (ctrl 0..255 -> tendon target)
# Grip force. The real gripper squeezes at the configured force (FrankaDuoEnv: 50 N per finger); RCS's
# SimGripper ignores the force argument and its servo has no force limit, so a closed grasp squeezes with
# whatever the servo error gives: ~280 N per pad on a 40 mm cube, 130-460 N over 20-60 mm (real2sim/pick_sim.py,
# 2026-12-16). Capping the tendon actuator force gives a per-pad normal force of ~8.8 N per unit of actuator
# force, nearly independent of the grasp width (8.5-9.1 over 20-60 mm), so the cap is newtons / 8.8.
GRIP_FORCE_N = 50.0
PAD_N_PER_ACTUATOR = 8.8


def apply_gripper_width_map(cfg):
    """Normalized width = pad gap / 85 mm at both ends (command and observation)."""
    for gc in (cfg.gripper_cfgs or {}).values():
        gc.max_actuator_width, gc.min_actuator_width = CTRL_OPEN, CTRL_CLOSED
        gc.max_joint_width, gc.min_joint_width = Q_OPEN, Q_CLOSED
    return cfg


def apply_gripper_servo(env, kp: float = SERVO_KP, kv: float = SERVO_KV):
    """Stiffer finger servo on every Robotiq actuator in the scene (same ctrl -> target map)."""
    m = env.get_wrapper_attr("sim").model
    n = 0
    for i in range(m.nu):
        if m.actuator(i).name.endswith("fingers_actuator"):
            m.actuator_gainprm[i][0] = _MENAGERIE_GAIN_PER_KP * kp
            m.actuator_biasprm[i][1], m.actuator_biasprm[i][2] = -kp, -kv
            n += 1
    if n == 0:
        raise RuntimeError("no *fingers_actuator in the sim model")
    return env


def apply_gripper_force(model_or_env, newtons: float = GRIP_FORCE_N):
    """Cap every Robotiq finger actuator so a closed grasp squeezes with ~newtons per pad (None: no cap)."""
    m = model_or_env if hasattr(model_or_env, "actuator_forcerange") else model_or_env.get_wrapper_attr("sim").model
    n = 0
    for i in range(m.nu):
        if m.actuator(i).name.endswith("fingers_actuator"):
            if newtons is None:
                m.actuator_forcelimited[i] = 0
            else:
                lim = float(newtons) / PAD_N_PER_ACTUATOR
                m.actuator_forcelimited[i] = 1
                m.actuator_forcerange[i] = [-lim, lim]
            n += 1
    if n == 0:
        raise RuntimeError("no *fingers_actuator in the sim model")
    return model_or_env


class GripperShaper:
    """Per-arm command delay + rate limit, one call per policy tick."""

    def __init__(self, dt: float, delay_ticks: int = DELAY_TICKS, max_speed_mm_s: float = MAX_SPEED_MM_S,
                 w0: float = 1.0):
        self.step_max = max_speed_mm_s / OPEN_GAP_MM * dt
        self.delay = delay_ticks
        self.reset(w0)

    def reset(self, w0: float = 1.0):
        self.hist = [float(w0)] * (self.delay + 1)
        self.target = float(w0)

    def __call__(self, cmd: float) -> float:
        self.hist = [*self.hist[1:], float(np.clip(cmd, 0.0, 1.0))]
        self.target += float(np.clip(self.hist[0] - self.target, -self.step_max, self.step_max))
        return self.target


class GripperShaperWrapper(gym.Wrapper):
    """Outermost wrapper on a duo (or single-arm) RCS sim env: action[arm]["gripper"] goes through a
    GripperShaper per arm. The policy-visible action space is unchanged."""

    def __init__(self, env, dt: float, **kw):
        super().__init__(env)
        self.dt, self.kw = dt, kw
        self.shapers: dict[Any, GripperShaper] = {}

    def _shape(self, action: dict, key=None) -> dict:
        action = dict(action)
        if "gripper" in action:
            g = np.asarray(action["gripper"], dtype=np.float32).reshape(-1)
            sh = self.shapers.setdefault(key, GripperShaper(self.dt, **self.kw))
            action["gripper"] = np.array([sh(float(g[0]))], dtype=np.float32)
            return action
        return {k: (self._shape(v, k) if isinstance(v, dict) else v) for k, v in action.items()}

    def step(self, action):
        return self.env.step(self._shape(action))

    def reset(self, **kw):
        for sh in self.shapers.values():
            sh.reset(1.0)  # RCS resets the sim gripper open
        return self.env.reset(**kw)


def make_realistic_gripper(env, dt: float = 0.05):
    """apply_gripper_servo + apply_gripper_force + GripperShaperWrapper on an env built with
    apply_gripper_width_map(cfg)."""
    return GripperShaperWrapper(apply_gripper_force(apply_gripper_servo(env)), dt)
