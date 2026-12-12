"""Tests for the real-to-sim matching options of SimRobotConfig (joint target ramp, dof parameters,
bias torque) and for EmptyWorldFR3DuoMatched against recorded real FR3 data."""

import copy
from pathlib import Path

import numpy as np
import pytest
from rcs.envs.base import ControlMode, RelativeTo
from rcs.envs.configs import (
    FR3_DUO_MATCHED_PARAMS,
    FR3_REAL_JOINT_KP,
    EmptyWorldFR3Duo,
    EmptyWorldFR3DuoMatched,
)

DATA_DIR = Path(__file__).parent / "data"
GRIPPER_OPEN = np.array([1.0], dtype=np.float32)


def make_env(creator, **overrides):
    cfg = copy.deepcopy(creator.config())
    cfg.control_mode = ControlMode.JOINTS
    cfg.camera_cfgs = None
    cfg.headless = True
    cfg.sim_cfg.realtime = False
    cfg.max_relative_movement = None
    cfg.relative_to = RelativeTo.NONE
    cfg.wrapper_cfg.home_on_reset = False
    for k, v in overrides.items():
        setattr(cfg, k, v)
    env = creator.create_env(cfg)
    env.reset()
    return env


def handles(env, arm):
    robot = env.unwrapped.envs[arm].get_wrapper_attr("robot") if hasattr(env.unwrapped, "envs") else None
    if robot is None:
        robot = env.env.envs[arm].get_wrapper_attr("robot")
    sim = env.get_wrapper_attr("sim")
    acts = [sim.model.actuator(f"robot{arm}_fr3_joint{i}").id for i in range(1, 8)]
    dofs = [sim.model.jnt_dofadr[sim.model.joint(f"robot{arm}_fr3_joint{i}").id] for i in range(1, 8)]
    return robot, sim, np.array(acts), np.array(dofs)


@pytest.fixture()
def matched():
    env = make_env(EmptyWorldFR3DuoMatched())
    yield env
    env.close()


class TestJointInterpolation:
    def test_default_jumps(self):
        env = make_env(EmptyWorldFR3Duo())
        robot, sim, acts, _ = handles(env, "right")
        assert robot.get_config().joint_interpolation_time == 0.0
        q1 = robot.get_joint_position() + 0.1
        robot.set_joint_position(q1)
        np.testing.assert_allclose(sim.data.ctrl[acts], q1)
        env.close()

    def test_ramp_over_one_period(self, matched):
        robot, sim, acts, _ = handles(matched, "right")
        q0 = robot.get_joint_position()
        robot.set_joints_hard(q0)
        q1 = q0 + 0.1
        robot.set_joint_position(q1)
        # starts at the previous target, then moves linearly over 1 / 20 Hz = 25 steps of 2 ms
        np.testing.assert_allclose(sim.data.ctrl[acts], q0)
        n = round(0.05 / sim.model.opt.timestep)
        for k in range(1, n + 1):
            sim.step(1)
            np.testing.assert_allclose(sim.data.ctrl[acts], q0 + min(k / n, 1.0) * (q1 - q0), atol=1e-9)
        # after the ramp the callback no longer writes the setpoint
        sim.data.ctrl[acts] = q0
        sim.step(3)
        np.testing.assert_allclose(sim.data.ctrl[acts], q0)

    def test_ramps_from_previous_target(self, matched):
        robot, sim, acts, _ = handles(matched, "right")
        q0 = robot.get_joint_position()
        robot.set_joints_hard(q0)
        robot.set_joint_position(q0 + 0.1)
        sim.step(5)  # interrupted ramp
        robot.set_joint_position(q0 + 0.2)
        np.testing.assert_allclose(sim.data.ctrl[acts], q0 + 0.1)

    def test_set_joints_hard_ends_ramp(self, matched):
        robot, sim, acts, _ = handles(matched, "right")
        q0 = robot.get_joint_position()
        robot.set_joint_position(q0 + 0.1)
        sim.step(3)
        robot.set_joints_hard(q0)
        sim.step(3)
        np.testing.assert_allclose(sim.data.ctrl[acts], q0)


class TestMatchedParameters:
    def test_written_into_model(self, matched):
        robot, sim, acts, dofs = handles(matched, "right")
        p = FR3_DUO_MATCHED_PARAMS["right"]
        assert FR3_DUO_MATCHED_PARAMS["left"] is not None
        m = sim.model
        np.testing.assert_allclose(m.dof_frictionloss[dofs], p["joint_frictionloss"])
        np.testing.assert_allclose(m.dof_damping[dofs], p["joint_damping"])
        np.testing.assert_allclose(m.dof_armature[dofs], p["joint_armature"])
        np.testing.assert_allclose(m.actuator_biasprm[acts, 0], p["joint_bias_torque"])
        np.testing.assert_allclose(m.actuator_gainprm[acts, 0], FR3_REAL_JOINT_KP)

    def test_wrong_size_raises(self, matched):
        robot, _, _, _ = handles(matched, "right")
        cfg = robot.get_config()
        cfg.joint_damping = [0.1] * 6
        with pytest.raises(RuntimeError):
            robot.set_config(cfg)


def replay(env, arm, q_start, q_target):
    robot, sim, _, _ = handles(env, arm)
    other = "left" if arm == "right" else "right"
    other_robot, _, _, _ = handles(env, other)
    q_other = other_robot.get_config().q_home
    robot.set_joints_hard(q_start)
    other_robot.set_joints_hard(q_other)
    sim.data.qvel[:] = 0
    q = []
    for qt in q_target:
        env.step({arm: {"joints": qt, "gripper": GRIPPER_OPEN}, other: {"joints": q_other, "gripper": GRIPPER_OPEN}})
        q.append(robot.get_joint_position())
    return np.array(q)


@pytest.mark.parametrize("arm", ["right", "left"])
@pytest.mark.parametrize(("name", "joint", "max_rmse_mrad"), [("step_j2_a0.2", 2, 2.0), ("chirp_j4", 4, 2.0)])
def test_matched_tracks_real_fr3(matched, arm, name, joint, max_rmse_mrad):
    """Open-loop replay of recorded real runs of each duo arm (20 Hz joint targets). Fitted values
    give ~1-1.5 mrad RMSE; the unmatched default sim gives ~20 mrad."""
    d = np.load(DATA_DIR / f"fr3_duo_{arm}_matching.npz")
    q = replay(matched, arm, d[f"{name}/q_start"], d[f"{name}/q_target"])
    rmse = np.sqrt(np.mean((q[:, joint - 1] - d[f"{name}/q_real"][:, joint - 1]) ** 2)) * 1e3
    assert rmse < max_rmse_mrad
