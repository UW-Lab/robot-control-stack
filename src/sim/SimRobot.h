#ifndef RCS_SIMROBOT_H
#define RCS_SIMROBOT_H
#include <mujoco/mujoco.h>
#include <rcs/Kinematics.h>
#include <rcs/Pose.h>
#include <rcs/Robot.h>
#include <rcs/utils.h>

#include <numbers>

#include "sim/sim.h"

namespace rcs {
namespace sim {

struct SimRobotConfig : common::RobotConfig {
  common::RobotPlatform robot_platform = common::RobotPlatform::SIMULATION;
  double joint_rotational_tolerance =
      .05 * (std::numbers::pi / 180.0);    // 0.05 degree
  double seconds_between_callbacks = 0.1;  // 10 Hz
  bool trajectory_trace = false;
  std::vector<std::string> arm_collision_geoms{
      "fr3_link0_collision", "fr3_link1_collision", "fr3_link2_collision",
      "fr3_link3_collision", "fr3_link4_collision", "fr3_link5_collision",
      "fr3_link6_collision", "fr3_link7_collision"};
  std::vector<std::string> joints = {
      "fr3_joint1", "fr3_joint2", "fr3_joint3", "fr3_joint4",
      "fr3_joint5", "fr3_joint6", "fr3_joint7",
  };
  std::vector<std::string> actuators = {
      "fr3_joint1", "fr3_joint2", "fr3_joint3", "fr3_joint4",
      "fr3_joint5", "fr3_joint6", "fr3_joint7",
  };
  std::optional<std::vector<double>> kp;
  std::optional<std::vector<double>> kv;
  /* Joint target interpolation in seconds of simulation time. 0 (default)
   * jumps the actuator setpoint to every new joint target. > 0 ramps the
   * setpoint linearly from the previous target to the new one over this time,
   * updated every physics step, like the real FR3's
   * LinearJointPositionTrajInterpolator (rcs_fr3). < 0 uses
   * 1 / SimConfig::frequency, i.e. one control period in async mode. */
  double joint_interpolation_time = 0.0;
  /* Per-joint dof parameters written into the model; None keeps the MuJoCo
   * XML values. */
  std::optional<std::vector<double>> joint_frictionloss;
  std::optional<std::vector<double>> joint_damping;
  std::optional<std::vector<double>> joint_armature;
  /* Per-joint constant torque in Nm added by the position actuators (their
   * affine bias term), e.g. the gravity-model or torque-sensor offset of a
   * real arm. None keeps the MuJoCo XML value. */
  std::optional<std::vector<double>> joint_bias_torque;
  /* Setpoint update period of the joint target ramp in seconds; 0 (default)
   * updates it every physics step. The real FR3 interpolator updates it at
   * 500 Hz (0.002). */
  double joint_interpolation_period = 0.0;
  /* Torque-level joint control, like the real FR3 joint impedance controller
   * (rcs_fr3 Franka::joint_controller) instead of MuJoCo position actuators:
   * every physics step tau = kp (q_d - q) - kv dq, rate-limited against the
   * torque of the previous step (joint_torque_rate, Nm/s, like
   * franka::limitRate; <= 0: no limit) and clamped to joint_torque_limit (Nm).
   * The arm's actuators become torque motors (gain 1, no bias, no ctrl
   * limits). Requires kp/kv; joint_bias_torque is added after the limits. */
  bool joint_torque_control = false;
  double joint_torque_rate = 0.0;
  std::optional<std::vector<double>> joint_torque_limit;
  std::string base = "base";

  void add_prefix(const std::string& id) {
    for (auto& s : this->arm_collision_geoms) {
      s = id + s;
    }
    for (auto& s : this->joints) {
      s = id + s;
    }
    for (auto& s : this->actuators) {
      s = id + s;
    }
    this->attachment_site = id + this->attachment_site;
    this->base = id + this->base;
  }
};

struct SimRobotState : common::RobotState {
  common::VectorXd previous_angles;
  common::VectorXd target_angles;
  common::Pose inverse_tcp_offset;
  bool ik_success = true;
  bool collision = false;
  bool is_moving = false;
  bool is_arrived = false;
};

/* Torque-level joint controller state */
struct JointTorqueControl {
  common::VectorXd q_d;        // current setpoint
  common::VectorXd tau_last;   // torque applied in the last physics step
  common::VectorXd tau_next;   // torque for the next physics step
};

/* Linear ramp of the actuator setpoints between two joint targets */
struct JointInterpolation {
  bool active = false;
  common::VectorXd start;
  common::VectorXd goal;
  double start_time = 0;
  double duration = 0;
};

class SimRobot : public common::Robot {
 public:
  SimRobot(std::shared_ptr<rcs::sim::Sim> sim,
           std::shared_ptr<common::Kinematics> ik, SimRobotConfig cfg,
           bool register_convergence_callback = true);
  ~SimRobot() override;
  bool set_config(const SimRobotConfig& cfg);
  SimRobotConfig* get_config() override;
  SimRobotState* get_state() override;
  common::Pose get_cartesian_position() override;
  common::Pose get_cartesian_flange_position() override;
  void set_joint_position(const common::VectorXd& q) override;
  common::VectorXd get_joint_position() override;
  void move_home() override;
  void set_cartesian_position(const common::Pose& pose) override;
  common::Pose get_base_pose_in_world_coordinates() override;
  std::optional<std::shared_ptr<common::Kinematics>> get_ik() override;
  void reset() override;
  void set_joints_hard(const common::VectorXd& q);
  void clear_collision_flag();
  void close() override {};

 private:
  SimRobotConfig cfg;
  SimRobotState state;
  std::shared_ptr<Sim> sim;
  std::shared_ptr<common::Kinematics> m_ik;
  JointInterpolation interpolation;
  JointTorqueControl torque_ctrl;
  struct ActuatorDefaults {
    std::vector<double> gainprm, biasprm;
    std::vector<int> ctrllimited;
  } actuator_defaults;
  void interpolation_callback();
  void compute_torque();
  void reset_torque_control(const common::VectorXd& q);
  void stop_interpolation(const common::VectorXd& q);
  void set_ctrl(const common::VectorXd& q);
  struct {
    std::set<size_t> cgeom;
    int attachment_site;
    std::vector<int> joints;
    std::vector<int> actuators;
    int base;
  } ids;
  void is_moving_callback();
  void is_arrived_callback();
  bool collision_callback();
  bool convergence_callback();
  void init_ids();
  void construct();
  void m_reset();
  common::VectorXd m_get_joint_position();
};
}  // namespace sim
}  // namespace rcs
#endif  // RCS_SIMROBOT_H
