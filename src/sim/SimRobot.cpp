#include "SimRobot.h"

#include <Eigen/src/Core/Matrix.h>
#include <math.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "mujoco/mjdata.h"
#include "mujoco/mjmodel.h"
#include "mujoco/mujoco.h"
#include "rcs/Robot.h"

namespace rcs {
namespace sim {

// TODO: check dof contraints
// TODO: use C++11 feature to call one constructor from another
SimRobot::SimRobot(std::shared_ptr<Sim> sim,
                   std::shared_ptr<common::Kinematics> ik, SimRobotConfig cfg,
                   bool register_convergence_callback)
    : sim{sim}, cfg{cfg}, state{}, m_ik(ik) {
  this->init_ids();
  // the MuJoCo XML actuators, restored by every set_config
  for (int act : this->ids.actuators) {
    auto& a = this->actuator_defaults;
    const mjtNum* gain = this->sim->m->actuator_gainprm + act * mjNGAIN;
    const mjtNum* bias = this->sim->m->actuator_biasprm + act * mjNBIAS;
    a.gainprm.insert(a.gainprm.end(), gain, gain + mjNGAIN);
    a.biasprm.insert(a.biasprm.end(), bias, bias + mjNBIAS);
    a.ctrllimited.push_back(this->sim->m->actuator_ctrllimited[act]);
  }
  this->set_config(cfg);
  if (register_convergence_callback) {
    this->sim->register_cb(std::bind(&SimRobot::is_arrived_callback, this),
                           this->cfg.seconds_between_callbacks);
    this->sim->register_cb(std::bind(&SimRobot::is_moving_callback, this),
                           this->cfg.seconds_between_callbacks);
    this->sim->register_all_cb(std::bind(&SimRobot::convergence_callback, this),
                               this->cfg.seconds_between_callbacks);
  }
  this->sim->register_any_cb(std::bind(&SimRobot::collision_callback, this),
                             this->cfg.seconds_between_callbacks);
  // every physics step: advances a ramp in progress and, with torque-level
  // control, computes the torque for the next step. On reset (or the
  // simulation time going backwards) the ramp is dropped.
  this->sim->register_cb(std::bind(&SimRobot::interpolation_callback, this), 0,
                         [this]() {
                           this->interpolation.active = false;
                           if (this->cfg.joint_torque_control)
                             this->reset_torque_control(
                                 this->m_get_joint_position());
                         });
  this->m_reset();
}

SimRobot::~SimRobot() {}

void SimRobot::move_home() {
  if (this->cfg.q_home.has_value()) {
    this->set_joint_position(this->cfg.q_home.value());
  } else {
    std::cerr
        << "Warning: No home position defined for robot, cannot move home."
        << std::endl;
  }
}

void SimRobot::init_ids() {
  std::string name;
  // Collision geoms
  for (size_t i = 0; i < std::size(this->cfg.arm_collision_geoms); ++i) {
    name = this->cfg.arm_collision_geoms[i];
    int id = mj_name2id(this->sim->m, mjOBJ_GEOM, name.c_str());
    if (id == -1) {
      throw std::runtime_error(std::string("No geom named " + name));
    }
    this->ids.cgeom.insert(id);
  }
  // Attachment Site
  name = this->cfg.attachment_site;
  this->ids.attachment_site =
      mj_name2id(this->sim->m, mjOBJ_SITE, name.c_str());
  if (this->ids.attachment_site == -1) {
    throw std::runtime_error(std::string("No site named " + name));
  }
  // Base
  name = this->cfg.base;
  this->ids.base = mj_name2id(this->sim->m, mjOBJ_BODY, name.c_str());
  if (this->ids.base == -1) {
    throw std::runtime_error(std::string("No body named " + name));
  }
  // Joints
  for (size_t i = 0; i < std::size(this->cfg.joints); ++i) {
    name = this->cfg.joints[i];
    this->ids.joints.push_back(
        mj_name2id(this->sim->m, mjOBJ_JOINT, name.c_str()));
    if (this->ids.joints[i] == -1) {
      throw std::runtime_error(std::string("No joint named " + name));
    }
  }
  // Actuators
  for (size_t i = 0; i < std::size(this->cfg.actuators); ++i) {
    name = this->cfg.actuators[i];
    this->ids.actuators.push_back(
        mj_name2id(this->sim->m, mjOBJ_ACTUATOR, name.c_str()));
    if (this->ids.actuators[i] == -1) {
      throw std::runtime_error(std::string("No actuator named " + name));
    }
  }
}

bool SimRobot::set_config(const SimRobotConfig& cfg) {
  this->cfg = cfg;
  this->state.inverse_tcp_offset = cfg.tcp_offset.inverse();
  // start from the MuJoCo XML actuators, so that set_config can be repeated
  for (size_t i = 0; i < std::size(this->ids.actuators); ++i) {
    int act = this->ids.actuators[i];
    const auto& a = this->actuator_defaults;
    std::copy_n(a.gainprm.begin() + i * mjNGAIN, mjNGAIN,
                this->sim->m->actuator_gainprm + act * mjNGAIN);
    std::copy_n(a.biasprm.begin() + i * mjNBIAS, mjNBIAS,
                this->sim->m->actuator_biasprm + act * mjNBIAS);
    this->sim->m->actuator_ctrllimited[act] = a.ctrllimited[i];
  }
  if (cfg.kp.has_value() != cfg.kv.has_value())
    throw std::runtime_error("kp and kv must both be set or unset");
  if (cfg.kp.has_value()) {
    size_t n = std::size(this->ids.actuators);
    if (cfg.kp->size() != n || cfg.kv->size() != n)
      throw std::runtime_error("kp/kv size must match number of joints");
    for (size_t i = 0; i < n; ++i) {
      int act = this->ids.actuators[i];
      if (this->sim->m->actuator_gaintype[act] != mjGAIN_FIXED ||
          this->sim->m->actuator_biastype[act] != mjBIAS_AFFINE)
        throw std::runtime_error("kp/kv require a position actuator");
      this->sim->m->actuator_gainprm[act * mjNGAIN + 0] = (*cfg.kp)[i];
      this->sim->m->actuator_biasprm[act * mjNBIAS + 1] = -(*cfg.kp)[i];
      this->sim->m->actuator_biasprm[act * mjNBIAS + 2] = -(*cfg.kv)[i];
    }
  }
  size_t n = std::size(this->ids.joints);
  auto check_size = [n](const std::optional<std::vector<double>>& v,
                        const std::string& name) {
    if (v.has_value() && v->size() != n)
      throw std::runtime_error(name + " size must match number of joints");
  };
  check_size(cfg.joint_frictionloss, "joint_frictionloss");
  check_size(cfg.joint_damping, "joint_damping");
  check_size(cfg.joint_armature, "joint_armature");
  check_size(cfg.joint_bias_torque, "joint_bias_torque");
  for (size_t i = 0; i < n; ++i) {
    int dof = this->sim->m->jnt_dofadr[this->ids.joints[i]];
    if (cfg.joint_frictionloss.has_value())
      this->sim->m->dof_frictionloss[dof] = (*cfg.joint_frictionloss)[i];
    if (cfg.joint_damping.has_value())
      this->sim->m->dof_damping[dof] = (*cfg.joint_damping)[i];
    if (cfg.joint_armature.has_value())
      this->sim->m->dof_armature[dof] = (*cfg.joint_armature)[i];
  }
  check_size(cfg.joint_torque_limit, "joint_torque_limit");
  if (cfg.joint_torque_control) {
    if (!cfg.kp.has_value())
      throw std::runtime_error("joint_torque_control requires kp/kv");
    // pure torque motors: force = ctrl
    for (int act : this->ids.actuators) {
      this->sim->m->actuator_gainprm[act * mjNGAIN + 0] = 1.0;
      for (int k = 0; k < 3; ++k)
        this->sim->m->actuator_biasprm[act * mjNBIAS + k] = 0.0;
      this->sim->m->actuator_ctrllimited[act] = 0;
    }
    this->reset_torque_control(this->m_get_joint_position());
  } else if (cfg.joint_bias_torque.has_value()) {
    for (size_t i = 0; i < std::size(this->ids.actuators); ++i) {
      int act = this->ids.actuators[i];
      if (this->sim->m->actuator_biastype[act] != mjBIAS_AFFINE)
        throw std::runtime_error(
            "joint_bias_torque requires a position actuator");
      this->sim->m->actuator_biasprm[act * mjNBIAS + 0] =
          (*cfg.joint_bias_torque)[i];
    }
  }
  return true;
}

void SimRobot::set_ctrl(const common::VectorXd& q) {
  if (this->cfg.joint_torque_control) {
    // the setpoint of the torque controller; the torque for the next physics
    // step is recomputed from it (idempotent: limits count from tau_last)
    this->torque_ctrl.q_d = q;
    this->compute_torque();
    return;
  }
  for (size_t i = 0; i < std::size(this->ids.actuators); ++i) {
    this->sim->d->ctrl[this->ids.actuators[i]] = q[i];
  }
}

void SimRobot::reset_torque_control(const common::VectorXd& q) {
  size_t n = std::size(this->ids.actuators);
  this->torque_ctrl.q_d = q;
  this->torque_ctrl.tau_last = common::VectorXd::Zero(n);
  this->torque_ctrl.tau_next = common::VectorXd::Zero(n);
  for (int act : this->ids.actuators) this->sim->d->ctrl[act] = 0.0;
  this->compute_torque();
}

void SimRobot::compute_torque() {
  auto& tc = this->torque_ctrl;
  const auto& kp = *this->cfg.kp;
  const auto& kv = *this->cfg.kv;
  double max_step = this->cfg.joint_torque_rate * this->sim->m->opt.timestep;
  for (size_t i = 0; i < std::size(this->ids.actuators); ++i) {
    int jnt = this->ids.joints[i];
    double q = this->sim->d->qpos[this->sim->m->jnt_qposadr[jnt]];
    double dq = this->sim->d->qvel[this->sim->m->jnt_dofadr[jnt]];
    double tau = kp[i] * (tc.q_d[i] - q) - kv[i] * dq;
    if (this->cfg.joint_torque_rate > 0)
      tau = tc.tau_last[i] +
            std::clamp(tau - tc.tau_last[i], -max_step, max_step);
    if (this->cfg.joint_torque_limit.has_value()) {
      double lim = (*this->cfg.joint_torque_limit)[i];
      tau = std::clamp(tau, -lim, lim);
    }
    tc.tau_next[i] = tau;
    double bias = this->cfg.joint_bias_torque.has_value()
                      ? (*this->cfg.joint_bias_torque)[i]
                      : 0.0;
    this->sim->d->ctrl[this->ids.actuators[i]] = tau + bias;
  }
}

void SimRobot::stop_interpolation(const common::VectorXd& q) {
  this->interpolation.active = false;
  this->interpolation.goal = q;
}

void SimRobot::interpolation_callback() {
  // called after every physics step: the torque computed for it was applied
  if (this->cfg.joint_torque_control)
    this->torque_ctrl.tau_last = this->torque_ctrl.tau_next;
  auto& ip = this->interpolation;
  if (ip.active) {
    double elapsed = this->sim->d->time - ip.start_time;
    double period = this->cfg.joint_interpolation_period;
    if (period > 0)  // setpoint updates on a fixed grid, e.g. 500 Hz
      elapsed = std::floor(elapsed / period + 1e-6) * period;
    double frac = std::clamp(elapsed / ip.duration, 0.0, 1.0);
    if (frac >= 1.0) ip.active = false;
    this->set_ctrl(ip.start + frac * (ip.goal - ip.start));
  } else if (this->cfg.joint_torque_control) {
    this->compute_torque();
  }
}

SimRobotConfig* SimRobot::get_config() {
  SimRobotConfig* cfg = new SimRobotConfig();
  *cfg = this->cfg;
  return cfg;
}

SimRobotState* SimRobot::get_state() {
  SimRobotState* state = new SimRobotState();
  *state = this->state;
  return state;
}

common::Pose SimRobot::get_cartesian_position() {
  return this->get_cartesian_flange_position() * cfg.tcp_offset;
}

common::Pose SimRobot::get_cartesian_flange_position() {
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> rotation(
      this->sim->d->site_xmat + 9 * this->ids.attachment_site);
  Eigen::Vector3d translation(this->sim->d->site_xpos +
                              3 * this->ids.attachment_site);
  common::Pose attachment_site(Eigen::Matrix3d(rotation), translation);
  return this->to_pose_in_robot_coordinates(attachment_site);
}

void SimRobot::set_joint_position(const common::VectorXd& q) {
  this->state.target_angles = q;
  this->state.previous_angles = this->get_joint_position();
  this->state.is_moving = true;
  this->state.is_arrived = false;
  double duration = this->cfg.joint_interpolation_time;
  if (duration < 0) duration = 1.0 / this->sim->get_config().frequency;
  auto& ip = this->interpolation;
  if (duration <= 0) {
    this->stop_interpolation(q);
    this->set_ctrl(q);
    return;
  }
  // like the real interpolator: ramp from the previous target (not from the
  // current setpoint), or from the current position if there is none
  ip.start = ip.goal.size() == q.size() ? ip.goal : this->get_joint_position();
  ip.goal = q;
  ip.start_time = this->sim->d->time;
  ip.duration = duration;
  ip.active = true;
  this->set_ctrl(ip.start);
}

common::VectorXd SimRobot::get_joint_position() {
  return m_get_joint_position();
}

common::VectorXd SimRobot::m_get_joint_position() {
  common::VectorXd q(std::size(this->cfg.joints));
  for (size_t i = 0; i < std::size(this->cfg.joints); ++i) {
    q[i] = this->sim->d->qpos[this->sim->m->jnt_qposadr[this->ids.joints[i]]];
  }
  return q;
}

std::optional<std::shared_ptr<common::Kinematics>> SimRobot::get_ik() {
  return this->m_ik;
}

void SimRobot::set_cartesian_position(const common::Pose& pose) {
  // pose is assumed to be in the robots coordinate frame
  auto joint_vals = this->m_ik->inverse(pose, this->get_joint_position(),
                                        this->cfg.tcp_offset);
  if (joint_vals.has_value()) {
    this->state.ik_success = true;
    this->set_joint_position(joint_vals.value());
  } else {
    this->state.ik_success = false;
  }
}
void SimRobot::is_moving_callback() {
  common::VectorXd current_angles = this->get_joint_position();
  // difference of the largest element is smaller than threshold
  this->state.is_moving =
      (current_angles - this->state.previous_angles).cwiseAbs().maxCoeff() >
      0.0001;
  this->state.previous_angles = current_angles;
}

void SimRobot::is_arrived_callback() {
  common::VectorXd current_angles = this->get_joint_position();
  this->state.is_arrived =
      (current_angles - this->state.target_angles).cwiseAbs().maxCoeff() <
      this->cfg.joint_rotational_tolerance;
}

bool SimRobot::collision_callback() {
  for (size_t i = 0; i < this->sim->d->ncon; ++i) {
    if (this->ids.cgeom.contains(this->sim->d->contact[i].geom[0]) ||
        this->ids.cgeom.contains(this->sim->d->contact[i].geom[1])) {
      this->state.collision = true;
      break;
    }
  }
  return this->state.collision;
}

void SimRobot::clear_collision_flag() { this->state.collision = false; }

bool SimRobot::convergence_callback() {
  /* When ik failed, the robot is not doing anything */
  if (not this->state.ik_success) {
    return true;
  }
  /* Otherwise we are done when we arrived and stopped moving */
  return this->state.is_arrived and not this->state.is_moving;
}

void SimRobot::m_reset() {
  this->state = SimRobotState();
  this->interpolation = JointInterpolation();
  // if has qhome
  if (this->cfg.q_home.has_value()) {
    this->set_joints_hard(this->cfg.q_home.value());
  }
  this->state.previous_angles = this->m_get_joint_position();
  this->state.target_angles = this->m_get_joint_position();
  this->state.is_arrived = true;
  this->state.is_moving = false;
}

void SimRobot::set_joints_hard(const common::VectorXd& q) {
  // TODO does not work for some reason
  this->state.target_angles = q;
  this->state.previous_angles = this->get_joint_position();
  for (size_t i = 0; i < std::size(this->ids.joints); ++i) {
    size_t jnt_id = this->ids.joints[i];
    size_t jnt_qposadr = this->sim->m->jnt_qposadr[jnt_id];
    this->sim->d->qpos[jnt_qposadr] = q[i];
    this->sim->d->ctrl[this->ids.actuators[i]] = q[i];
  }
  this->stop_interpolation(q);
  if (this->cfg.joint_torque_control) this->reset_torque_control(q);
}

common::Pose SimRobot::get_base_pose_in_world_coordinates() {
  Eigen::Map<Eigen::Vector3d> translation(this->sim->d->xpos +
                                          3 * this->ids.base);
  auto quat = this->sim->d->xquat + 4 * this->ids.base;
  Eigen::Quaterniond rotation(quat[0], quat[1], quat[2], quat[3]);
  return common::Pose(rotation, translation);
}

void SimRobot::reset() { this->m_reset(); }
}  // namespace sim
}  // namespace rcs
