#pragma once

#include <limits>

#include "api.h"
#include "policy/RLPolicyRuntime.h"
#include "policy/RLStateRunner.h"

#include <Eigen/Core>

#include <mc_control/fsm/Controller.h>
#include <mc_rtc/Configuration.h>
#include <mc_solver/DCMBarrierConstraint.h>
#include <mc_tasks/StaticWrenchTask.h>
#include <mc_tasks/TorqueJointTask.h>
#include <mc_tasks/WrenchTask.h>

#include <array>

#include <memory>
#include <optional>
#include <string>
#include <vector>

/**
 * @brief RL-QP Controller for deploying reinforcement learning policies on real robots.
 *
 * This controller bridges a trained RL policy (exported as ONNX) with mc_rtc's
 * whole-body QP framework augmented with Control Barrier Functions (CBFs).
 *
 * ## Control Pipeline
 *
 * At each policy step (typically 20ms):
 *   1. Build the observation vector from robot state (joint positions, velocities,
 *      IMU data, contact forces, velocity commands, etc.)
 *   2. Run inference: action = policy(observation)
 *   3. Compute position target: q* = action * action_scale + q_zero
 *   4. Compute desired torque via PD control: τ = Kp*(q* - q) - Kd*q̇
 *   5. Either:
 *      - (useQP=true)  Feed τ as input to TorqueJointTask inside the CBF-QP solver,
 *        which enforces joint limits, velocity limits, and self-collision constraints.
 *      - (useQP=false) Apply τ directly to the robot joints, bypassing the QP.
 *
 * ## Torque Equation
 *
 *   τ_i = clip(Kp_i * (q*_i - q_i) - Kd_i * q̇_i,  ±effort_limit_i)
 *
 * where:
 *   - q*_i  = action_i * action_scale_i + q_zero_i   (position target)
 *   - Kp_i  = pd_gains_ratio * kp_base_i
 *   - Kd_i  = sqrt(pd_gains_ratio) * kd_base_i
 *
 * ## Configuration
 *
 * All parameters are loaded from YAML config files :
 * etc/G1RLQPController.in.yaml :
 *  - policies root directory     Path where policy directories will be search for
 *  - default policy              Name of the first policy to run
 * {policy_root}/{policy_name} :
 * policy.yaml :
 *  - action_scale:      Per-joint scale applied to raw policy output (map: joint -> scale)
 *  - q0:                Reference joint positions (default pose), in radians
 *  - kp / kd:           PD gains per joint
 *  - use_QP:            Whether to route torques through the CBF-QP (true) or apply directly (false)
 *  - pd_gains_ratio:    Runtime gain scaling factor (1.0 = nominal gains)
 *  - action_joints:     Joints on which to apply the action. Can be a pre-registered name such as "legs"
 *  - period_s:          Policy inference period in seconds
 *  - frequency_hz:      Alternative to period_s; policy inference frequency in hertz
 *  observations.yaml :
 *  - training_convention     Convention to load default values and aliases from
 *  - list of observations and their parameters
 * {policy_root}/conventions.yaml : stores all known conventions (mjlab, isaaclab)
 *  - joint groups in training order
 *  - type aliases to correspond precisely to the name in the training environment.
 *  - observations defaults
 *
 * Contact forces must be log-compressed before insertion:
 *   f_obs = sign(f) * log(1 + |f|)
 *
 * @see utils.h for the observation/action state machine helpers.
 * @see RLPolicyInterface.h for ONNX inference wrapper.
 */

/**
 * @brief Cartesian tasks of one foot, driven by the policy output.
 *
 * With tau_d = Kp (q_rl - q) - Kd qdot (the RL joint PD torque, floating-base entries zero), given to the tasks as a
 * joint torque target (targetTorque), so that the projection uses the Jacobian of the current solver update:
 *  - wrenchTask:       target Jbar^T tau_d (dynamically consistent projection)
 *  - staticWrenchTask: target J^{+T} tau_d (kinematic projection)
 */
struct FootTasks
{
  std::string frame;
  /** Actuated joints between the floating base and the foot */
  std::vector<std::string> legJoints;

  std::shared_ptr<mc_tasks::WrenchTask> wrenchTask;
  std::shared_ptr<mc_tasks::StaticWrenchTask> staticWrenchTask;
};

struct G1RLQPController;

/** Optional controller settings of a test state, applied at start and restored at teardown:
 *  qpContacts, qpContactOffset, dcmBarrier (bool) */
struct StateOverrides
{
  void configure(const mc_rtc::Configuration & config);
  void apply(G1RLQPController & ctl, const std::string & state);
  void restore(G1RLQPController & ctl);

private:
  std::optional<bool> qpContacts_, qpContactOffset_, dcmBarrier_;
  bool prevQPContacts_ = false, prevQPContactOffset_ = true, prevDCMBarrier_ = false;
};

struct G1RLQPController_DLLAPI G1RLQPController : public mc_control::fsm::Controller
{
  G1RLQPController(mc_rbdyn::RobotModulePtr rm, double dt, const mc_rtc::Configuration & config);

  bool run() override;
  void reset(const mc_control::ControllerResetData & reset_data) override;

  void RLuseJoyStickInputs();
  void RLuseKeyboardInputs();

  /** @brief Enable or disable the CBF-QP layer at runtime. */
  void activateQPControl(bool activate);

  rlqp::RLPolicyRuntime & rlRuntime();
  const rlqp::RLPolicyRuntime & rlRuntime() const;

  void setMaxVelCmd(double new_max_vel_cmd)
  {
    maxVelCmd = new_max_vel_cmd;
  };
  void setMaxYawCmd(double new_max_yaw_cmd)
  {
    maxYawCmd = new_max_yaw_cmd;
  };

  /** @brief Torque-space whole-body task fed into the CBF-QP solver. */
  std::shared_ptr<mc_tasks::TorqueJointTask> torqueJointTask;

  /** @brief Total number of actuated joints (from robot().refJointOrder()). */
  int nbActuatedJoints = 0;

  /**
   * @brief Joint names in mc_rtc's reference order (robot().refJointOrder()).
   *
   * This order is used as the canonical ordering for all Eigen vectors
   * in this controller (kp_, kd_, q_zero, q_rl, etc.).
   */
  std::vector<std::string> jointNames;

  RLStateRunner rlStateRunner;

  /** @brief Cartesian tasks at the feet: [0] left, [1] right */
  std::array<FootTasks, 2> feet;
  /** @brief Actuated joints of both legs */
  std::vector<std::string> legJoints;
  /** @brief Weight of the feet tasks (feet_tasks/weight), higher than the TorqueJointTask one (torque_joint_weight) */
  double feetTasksWeight = 10000.0;
  /** @brief Compute tau_d from the current q_rl and state */
  void updateFeetTargets();
  /** @brief RL joint PD torque, full dof vector in RBDyn order (floating-base entries zero) */
  const Eigen::VectorXd & tauRL() const
  {
    return tauRL_;
  }

  /**
   * @brief Per-foot contact estimate, shared by the tilt anchor frame and the contact-aware feet tasks.
   *
   * Wrench exerted by the ground on each foot from the external joint torques of its leg (tau_ext = J^T f):
   *   f = (J J^T + lambda^2 I)^{-1} J tau_ext,leg, J = body Jacobian of the foot over its 6 leg joints.
   * It is expressed in the foot frame (encoders only, independent of the tilt estimate). The normal force is its z
   * component (sole normal), not filtered (no delay on the contact switch).
   */
  struct FootContact
  {
    sva::ForceVecd wrench = sva::ForceVecd::Zero(); // ground -> foot, foot frame
    double normalForce = 0.0; // >= 0
    double level = 0.0; // contact level in [0, 1] from contact_estimation thresholds
  };
  std::array<FootContact, 2> footContacts;
  /** @brief Share of the load on the left foot f_L / (f_L + f_R), 0.5 when both feet are unloaded */
  double leftLoadRatio = 0.5;
  /** @brief Update footContacts once per control iteration (no-op if already done in this iteration) */
  void updateFootContacts();

  std::pair<sva::PTransformd, Eigen::Vector3d> createContactAnchor(const mc_rbdyn::Robot & anchorRobot);

  /**
   * @brief Foot contacts in the QP (qp_contacts), switched from footContacts with a hysteresis.
   *
   * Dynamics: M qdd + C - tau_ext - sum J_c^T (F_c - F_hat_c) = tau. F_c is the total contact force (friction cones
   * and CoP in the sole apply to it) and F_hat_c the contact force already in the observed tau_ext, estimated from
   * the leg joints (footContacts): the whole tau_ext stays in the dynamics (model error correction).
   */
  struct QPContacts
  {
    bool enabled = false;
    std::array<std::string, 2> surfaces = {"LeftFoot", "RightFoot"}; // [left, right]
    std::string envRobot = "ground";
    std::string envSurface = "AllGround";
    double friction = 1.0; // same as the simulator / ground
    double addForce = 100.0; // [N] add the contact above this normal force
    double removeForce = 30.0; // [N] remove it below this one
    bool useOffset = true; // contact force offset F_hat_c (false: F_c is the change of the observed contact force)
    // A contact is kept while its estimated wrench is in the contact wrench cone (fz > removeForce, CoP in the sole,
    // |f_t| / fz < friction) and added when fz > addForce, CoP copMargin inside the sole, |f_t| / fz < frictionMargin *
    // friction
    double copMargin = 0.02; // [m] CoP margin to add a contact
    double copKeepMargin = 0.005; // [m] CoP margin to keep it (< copMargin): removed before the foot rolls on an edge
    double frictionMargin = 0.8;
    std::array<Eigen::Vector2d, 2> copMin, copMax; // sole bounds in the surface frame
    std::array<bool, 2> detected = {false, false}; // contact detected (hysteresis above), whether or not in the QP
    std::array<bool, 2> active = {false, false}; // contact in the QP (enabled && detected)
    std::array<sva::ForceVecd, 2> estimate = {sva::ForceVecd::Zero(), sva::ForceVecd::Zero()}; // surface frame
    std::array<sva::ForceVecd, 2> offset = {sva::ForceVecd::Zero(), sva::ForceVecd::Zero()}; // surface frame
    std::array<Eigen::Vector2d, 2> cop = {Eigen::Vector2d::Zero(), Eigen::Vector2d::Zero()}; // estimate, surface frame
    std::array<double, 2> frictionRatio = {0.0, 0.0}; // estimate |f_t| / fz
  } qpContacts;

  /**
   * @brief Capture-point (DCM) control barrier function (dcm_barrier), see mc_solver::DCMBarrierConstraint.
   *
   * Keeps xi = c + cdot / omega in the convex hull of the soles of the QP contacts: n_i^T xidot + gamma h_i >= 0. In
   * single support the DCM has to leave the stance foot toward the next foothold, so by default (support: double) the
   * barrier only acts in double support. Soft by default (slack task) so that it never makes the QP infeasible.
   */
  struct DCMBarrier
  {
    bool enabled = false;
    // Region of the DCM (single_support):
    //  - Capture: every sole in contact enlarged by the step reach * exp(-omega * min_step_time) (one-step capture
    //    region, also in double support: a touchdown never shrinks the region), hull of them
    //  - Support: stance sole only (prevents stepping)
    //  - None: barrier off in single support
    enum class SingleSupport
    {
      Capture,
      Support,
      None
    };
    SingleSupport singleSupport = SingleSupport::Capture;
    // Step reach in the stance foot frame [m]: forward (+x), backward (-x), outward (away from the stance leg) and
    // inward (toward the other foot, small: the swing foot cannot cross the stance leg)
    double reachForward = 0.35, reachBackward = 0.25, reachOutward = 0.30, reachInward = 0.05;
    double minStepTime = 0.25; // [s] shortest swing duration of the policy
    double minCoMHeight = 0.4; // [m] CoM height above the soles below which the robot is considered fallen (off)
    double maxViolation = 0.1; // [m] DCM distance outside the region beyond which the barrier gives up (off)
    // Standing only: while the policy walks the DCM is routinely outside any capture region of the stance foot (it
    // leads the stance foot by ~v / omega): the barrier would fight every step. Active only once the velocity command
    // has stayed below standingCommand for standingDelay
    bool standingOnly = true;
    double standingCommand = 0.05; // [m/s, rad/s] command norm below which the policy is asked to stand
    double standingDelay = 1.0; // [s] time with a standing command before the barrier is active (end of the gait)
    double standingTime = 0.0; // runtime: time since the command became a standing command
    // contact_model: implicit (default): the barrier is written on tau with the contact-consistent dynamics of the
    // feet in contact, no contact in the QP; qp: written on qdd, needs the QP contacts (qp_contacts)
    bool implicitContacts = true;
    // Contact of the implicit model: added when the normal force > contactAddForce, kept while the normal force >
    // contactKeepForce or the foot stays on the ground (sole within contactHeight of the lowest foot, sole speed <
    // contactVelocity): an unloaded foot still on the ground can take load again (e.g. after a push)
    double contactAddForce = 30.0, contactKeepForce = 10.0, contactHeight = 0.005, contactVelocity = 0.1;
    double gamma = 5.0; // [1/s]
    double weight = 1e7; // slack task weight, <= 0: hard barrier
    std::shared_ptr<mc_solver::DCMBarrierConstraint> constraint;
    // Runtime state (logs/GUI)
    bool active = false;
    std::array<bool, 2> contacts = {false, false}; // feet in contact for the barrier
    std::string region = "off";
    std::vector<Eigen::Vector3d> polygon; // barrier region (world, counter-clockwise)
    double omega = 0.0;
  } dcmBarrier;

private:
  mc_rtc::Configuration config_;

  /** @brief Register data entries visible in mc_log_ui. */
  void addLog();
  /** @brief Register GUI elements visible in RViz and mc_mujoco. */
  void addGui();
  /** @brief Load robot parameters from config. */
  void initializeRobotBasics();
  /** @brief Create the Cartesian tasks at the feet from the "feet_tasks" configuration. */
  void initializeFeetTasks();

  /**
   * @brief Apply RL torques directly, bypassing the QP (useQP=false mode).
   *
   * Computes τ = Kp*(q_rl - q) - Kd*q̇ and writes it to robot().mbc().jointTorque.
   * @return true if bypass was applied, false if QP should run instead.
   */
  bool byPassQPControl();
  /** @brief Log warnings when joint position/velocity/torque limits are exceeded. */
  void computeLimits();
  void updateDynamicConstraints();
  void updateSelfCollisionConstraints();
  void updateConstraints();

private:
  bool printLimits_ = true;
  bool toggleJoystick = true;
  bool toggleKeyboard = false;
  bool controllerAvailable = false;

  std::string robotName_;

  // --- CBF-QP constraint parameters ---
  double velPercent_ = 0.9; // Percentage of the max velocity taking account in the joint velocity constraint.
  double dsPercent_ = 0.01; // Percentage of the max joint range taking account in the joint position limit constraint.
  double diPercent_ = 0.1; // Doesn't matter since di > ds. This variable is not used in the constraint dynamics.

  // --- CBF Gains ---
  // More details are explained in the paper cf. Readme.md.
  // TODO(robot) : These values must be tuned depending on the robot.
  double zeta_jointLimit_ = 1.1;
  double lambda_jointLimit_ = 100.0; // Same gain for joint position limits and velocity limits.
  double zeta_selfCollision_ = 1.1;
  double lambda_selfCollision_ = 100.0;

  rlqp::RLPolicyRuntime rlRuntime_;

  Eigen::VectorXd tauRL_;

  // --- Contact estimation (contact_estimation) ---
  double contactForceLow_ = 30.0; // [N] normal force under which the foot is not in contact (level 0)
  double contactForceHigh_ = 100.0; // [N] normal force above which the foot is fully in contact (level 1)
  double contactPinvDamping_ = 1e-2; // damping lambda of the leg Jacobian inverse
  uint64_t iteration_ = 0; // control iterations, incremented at the end of run()
  uint64_t contactIteration_ = std::numeric_limits<uint64_t>::max(); // iteration of the last updateFootContacts()
  void initializeContactEstimation();
  void initializeQPContacts();
  /** @brief Add/remove the QP foot contacts and set their force offsets, before the solver runs */
  void updateQPContacts();
  void initializeDCMBarrier();
  /** @brief Set the DCM barrier support polygon from the active QP contacts, before the solver runs */
  void updateDCMBarrier();

  // Anchor from for tilt estimation
  sva::PTransformd contactAnchorTf_;

  // --- Velocity Cmd Params ---
  std::vector<bool> DirectionButtons = std::vector<bool>(4, false); // Up, Down, Left, Right
  double joystickDeadZone = 0.02; // Dead zone for joystick inputs
  Eigen::Vector2d leftStick = Eigen::Vector2d(0.5, 0.5); // x (UP), y (LEFT)
  Eigen::Vector2d rightStick = Eigen::Vector2d(0.5, 0.5); // x (UP), y (LEFT)

  double maxVelCmd;
  double maxYawCmd;
};
