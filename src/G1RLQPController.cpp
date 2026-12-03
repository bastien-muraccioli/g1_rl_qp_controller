#include "G1RLQPController.h"

#include <RBDyn/Jacobian.h>
#include <RBDyn/MultiBodyConfig.h>

#include <mc_rtc/gui.h>
#include <mc_rtc/logging.h>

#include <fcntl.h>
#include <mc_joystick_plugin/joystick_inputs.h>
#include <termios.h>

#include <algorithm>
#include <cmath>

G1RLQPController::G1RLQPController(mc_rbdyn::RobotModulePtr rm, double dt, const mc_rtc::Configuration & config)
: mc_control::fsm::Controller(rm, dt, config, Backend::TVM)
{
  config_ = config;

  // Initialize Constraints
  //  These defaults provide joint-limit and self-collision protection
  updateConstraints();

  // Remove the default posture task created by the FSM
  solver().removeTask(getPostureTask(robot().name()));
  // Initialize Task
  // Low weight: the Cartesian feet tasks (feet_tasks/weight) have priority when they are active
  const double torqueJointWeight =
      config_.has("torque_joint_weight") ? static_cast<double>(config_("torque_joint_weight")) : 10.0;
  torqueJointTask = std::make_shared<mc_tasks::TorqueJointTask>(solver(), robot().robotIndex(), 100.0,
                                                                torqueJointWeight); // TODO(robot): tune stiffness
  solver().addTask(torqueJointTask);
  initializeRobotBasics();

  rlRuntime_.configure(config_, *this, torqueJointTask);
  initializeFeetTasks();
  initializeContactEstimation();
  initializeQPContacts();
  initializeDCMBarrier();

  addGui();
  addLog();

  mc_rtc::log::success("[G1RLQPController] init done");
}

bool G1RLQPController::run()
{
  // Use joystick plugin if present else jeyboard inputs
  controllerAvailable = datastore().has("Joystick::connected") && datastore().get<bool>("Joystick::connected");
  if(controllerAvailable && toggleJoystick)
    RLuseJoyStickInputs();
  else if(toggleKeyboard)
    RLuseKeyboardInputs();

  if(printLimits_) computeLimits();
  updateFootContacts(); // no-op if the anchor frame function already did it in this iteration
  updateQPContacts();
  updateDCMBarrier();
  bool run = mc_control::fsm::Controller::run(mc_solver::FeedbackType::ClosedLoopIntegrateReal);
  ++iteration_;
  if(byPassQPControl()) // Run RL without taking the QP into account
  {
    return true;
  }
  return run; // Return false if QP fails
}

void G1RLQPController::reset(const mc_control::ControllerResetData & reset_data)
{
  mc_control::fsm::Controller::reset(reset_data);
  rlRuntime_.reset(*this);
}

void G1RLQPController::RLuseJoyStickInputs()
{
  // Get joystick functions
  auto & stickFunc = datastore().get<std::function<Eigen::Vector2d(joystickAnalogicInputs)>>("Joystick::Stick");

  // Read sticks values
  leftStick = stickFunc(joystickAnalogicInputs::L_STICK);
  // Apply dead zone
  double vel_x = 0.0;
  if(std::abs(leftStick(0) - 0.5) > joystickDeadZone)
  {
    vel_x = (leftStick(0) - 0.5) * 2.0 * maxVelCmd;
  }
  double vel_y = 0.0;
  if(std::abs(leftStick(1) - 0.5) > joystickDeadZone)
  {
    vel_y = (leftStick(1) - 0.5) * 2.0 * maxVelCmd;
  }

  rightStick = stickFunc(joystickAnalogicInputs::R_STICK);
  double yaw_cmd = 0.0;
  if(std::abs(rightStick(1) - 0.5) > joystickDeadZone)
  {
    yaw_cmd = (rightStick(1) - 0.5) * 2.0 * maxYawCmd;
  }

  // Read D-pad buttons
  DirectionButtons = {datastore().get<bool>("Joystick::UpPad"), datastore().get<bool>("Joystick::DownPad"),
                      datastore().get<bool>("Joystick::LeftPad"), datastore().get<bool>("Joystick::RightPad")};

  for(size_t i = 0; i < DirectionButtons.size(); ++i)
  {
    if(DirectionButtons[i])
    {
      switch(i)
      {
        case 0: // Up
          vel_x += 1.0 * maxVelCmd;
          break;
        case 1: // Down
          vel_x -= 1.0 * maxVelCmd;
          break;
        case 2: // Left
          vel_y += 1.0 * maxVelCmd;
          break;
        case 3: // Right
          vel_y -= 1.0 * maxVelCmd;
          break;
        default:
          break;
      }
    }
  }
  rlRuntime_.setCommand({vel_x, vel_y, yaw_cmd});
}

void G1RLQPController::RLuseKeyboardInputs()
{
  struct Ctx
  {
    bool ready = false;
    termios old{};
    bool seen[4] = {};
    std::chrono::steady_clock::time_point ts[4];
    std::array<char, 64> buf{};
    size_t sz = 0;
  };
  static Ctx k;

  if(!k.ready)
  {
    if(::isatty(STDIN_FILENO) != 1) return;
    k.ready = true;
    ::tcgetattr(STDIN_FILENO, &k.old);
    termios raw = k.old;
    raw.c_lflag &= ~(ICANON | ECHO);
    raw.c_cc[VMIN] = raw.c_cc[VTIME] = 0;
    ::tcsetattr(STDIN_FILENO, TCSANOW, &raw);
    ::fcntl(STDIN_FILENO, F_SETFL, ::fcntl(STDIN_FILENO, F_GETFL, 0) | O_NONBLOCK);
  }

  char tmp[32];
  ssize_t n = ::read(STDIN_FILENO, tmp, sizeof(tmp));
  if(n > 0 && k.sz + n < 64) std::copy(tmp, tmp + n, k.buf.begin() + k.sz), k.sz += n;

  auto now = std::chrono::steady_clock::now();
  for(size_t i = 0; i + 2 < k.sz; ++i)
    if(k.buf[i] == 27 && k.buf[i + 1] == '[')
    {
      int idx = k.buf[i + 2] == 'A'   ? 0
                : k.buf[i + 2] == 'B' ? 1
                : k.buf[i + 2] == 'D' ? 2
                : k.buf[i + 2] == 'C' ? 3
                                      : -1;
      if(idx >= 0) k.seen[idx] = true, k.ts[idx] = now;
      i += 2;
    }
  std::copy(k.buf.begin() + (k.sz > 2 ? k.sz - 2 : 0), k.buf.begin() + k.sz, k.buf.begin());
  k.sz = k.sz > 2 ? 2 : 0;

  const auto active = [&](int i)
  { return k.seen[i] && std::chrono::duration_cast<std::chrono::milliseconds>(now - k.ts[i]).count() < 500; };
  rlRuntime_.setCommand({(active(0) ? maxVelCmd : 0.0) - (active(1) ? maxVelCmd : 0.0),
                         (active(2) ? maxVelCmd : 0.0) - (active(3) ? maxVelCmd : 0.0), rlRuntime_.command()(2)});
}

void G1RLQPController::activateQPControl(bool activate)
{
  rlRuntime_.setUseQP(activate);
}

rlqp::RLPolicyRuntime & G1RLQPController::rlRuntime()
{
  return rlRuntime_;
}

const rlqp::RLPolicyRuntime & G1RLQPController::rlRuntime() const
{
  return rlRuntime_;
}

void G1RLQPController::initializeRobotBasics()
{
  mc_rtc::log::info("[G1RLQPController] Using torque control mode");
  if(!datastore().has("ControlMode"))
  {
    datastore().make<std::string>("ControlMode", "Torque");
  }
  else
  {
    datastore().assign<std::string>("ControlMode", "Torque");
  }

  robotName_ = robot().name();
  jointNames = robot().refJointOrder();
  nbActuatedJoints = static_cast<int>(jointNames.size());
  if(!datastore().has("anchorFrameFunction"))
  {
    datastore().make_call("anchorFrameFunction",
                          [this](const mc_rbdyn::Robot & real_robot) { return createContactAnchor(real_robot); });
  }
}

void G1RLQPController::initializeFeetTasks()
{
  const mc_rtc::Configuration c = config_.has("feet_tasks") ? config_("feet_tasks") : mc_rtc::Configuration{};
  std::vector<std::string> frames = {"left_ankle_roll_link", "right_ankle_roll_link"};
  if(c.has("frames"))
  {
    frames = c("frames").operator std::vector<std::string>();
  }
  if(frames.size() != 2)
  {
    mc_rtc::log::error_and_throw("[G1RLQPController] feet_tasks: frames must hold [left, right], got {} frames",
                                 frames.size());
  }
  if(c.has("weight"))
  {
    feetTasksWeight = c("weight");
  }
  const double weight = feetTasksWeight;

  const auto & mb = robot().mb();
  legJoints.clear();
  for(size_t i = 0; i < feet.size(); ++i)
  {
    auto & foot = feet[i];
    foot.frame = frames[i];
    if(!robot().hasFrame(foot.frame))
    {
      mc_rtc::log::error_and_throw("[G1RLQPController] Foot frame {} not found in {}", foot.frame, robot().name());
    }
    const auto & frame = robot().frame(foot.frame);

    // Actuated joints on the path from the floating base to the foot
    foot.legJoints.clear();
    rbd::Jacobian jac(mb, frame.body());
    for(int jIdx : jac.jointsPath())
    {
      const auto & joint = mb.joint(jIdx);
      if(joint.dof() == 1)
      {
        foot.legJoints.push_back(joint.name());
      }
    }
    legJoints.insert(legJoints.end(), foot.legJoints.begin(), foot.legJoints.end());
    mc_rtc::log::info("[G1RLQPController] Foot {}: {} leg joints", foot.frame, foot.legJoints.size());

    foot.wrenchTask = std::make_shared<mc_tasks::WrenchTask>(frame, weight);
    foot.staticWrenchTask = std::make_shared<mc_tasks::StaticWrenchTask>(frame, weight);
  }
  tauRL_ = Eigen::VectorXd::Zero(mb.nrDof());
}

void G1RLQPController::updateFeetTargets()
{
  const auto & mb = robot().mb();
  const auto & mbc = robot().mbc();
  const auto & q_rl = rlRuntime_.q_rl();
  const auto & kp = rlRuntime_.kp();
  const auto & kd = rlRuntime_.kd();

  // tau_d = Kp (q_rl - q) - Kd qdot, same law and state as the TorqueJointTask
  tauRL_.setZero(mb.nrDof());
  for(size_t i = 0; i < jointNames.size(); ++i)
  {
    const auto jIdx = static_cast<int>(robot().jointIndexByName(jointNames[i]));
    const auto ju = static_cast<size_t>(jIdx);
    if(mbc.q[ju].empty())
    {
      continue;
    }
    const auto k = static_cast<Eigen::Index>(i);
    tauRL_(mb.jointPosInDof(jIdx)) = kp(k) * (q_rl(k) - mbc.q[ju][0]) - kd(k) * mbc.alpha[ju][0];
  }
}

bool G1RLQPController::byPassQPControl()
{
  if(rlRuntime_.useQP()) return false; // QP is not bypassed, do nothing

  robot().forwardKinematics();
  robot().forwardVelocity();
  robot().forwardAcceleration();

  Eigen::VectorXd tau_rl = Eigen::VectorXd::Zero(nbActuatedJoints);
  const std::vector<std::vector<double>> & q_mbc = robot().mbc().q;
  const std::vector<std::vector<double>> & q_dot_mbc = robot().mbc().alpha;

  int i = 0;
  for(const auto & joint_name : jointNames)
  {
    const double q = q_mbc[robot().jointIndexByName(joint_name)][0];
    const double q_dot = q_dot_mbc[robot().jointIndexByName(joint_name)][0];
    tau_rl(i) = rlRuntime_.kp()(i) * (rlRuntime_.q_rl()(i) - q) - rlRuntime_.kd()(i) * q_dot;
    robot().mbc().jointTorque[robot().jointIndexByName(joint_name)][0] = tau_rl(i);
    i++;
  }

  return true;
}

void G1RLQPController::addLog()
{
  // Robot State variables
  logger().addLogEntry("G1RLQPController_kp_base", [this]() { return rlRuntime_.kpBase(); });
  logger().addLogEntry("G1RLQPController_kd_base", [this]() { return rlRuntime_.kdBase(); });
  logger().addLogEntry("G1RLQPController_kp_current", [this]() { return rlRuntime_.kp(); });
  logger().addLogEntry("G1RLQPController_kd_current", [this]() { return rlRuntime_.kd(); });
  logger().addLogEntry("G1RLQPController_pd_gains_ratio", [this]() { return rlRuntime_.pdGainsRatio(); });

  // RL variables
  logger().addLogEntry("G1RLQPController_RL_q", [this]() { return rlRuntime_.q_rl(); });
  logger().addLogEntry("G1RLQPController_RL_qZero", [this]() { return rlRuntime_.q_zero(); });
  logger().addLogEntry("G1RLQPController_RL_currentObservation", [this]() { return rlRuntime_.currentObservation(); });
  logger().addLogEntry("G1RLQPController_RL_currentAction", [this]() { return rlRuntime_.currentAction(); });
  logger().addLogEntry("G1RLQPController_RL_currentActionScaled",
                       [this]() { return rlRuntime_.currentActionScaled(); });
  logger().addLogEntry("G1RLQPController_RL_actionScale", [this]() { return rlRuntime_.actionScale(); });
  logger().addLogEntry("G1RLQPController_RL_command", [this]() { return rlRuntime_.command(); });

  // Controller state variables
  logger().addLogEntry("G1RLQPController_useQP", [this]() { return rlRuntime_.useQP(); });

  // Log current policy (name and convention)
  logger().addLogEntry("G1RLQPController_currentPolicy", [this]() { return rlRuntime_.currentPolicyName(); });
  logger().addLogEntry("G1RLQPController_observationConvention", [this]() { return rlRuntime_.conventionName(); });
  logger().addLogEntry("G1RLQPController_RL_phase", [this]() { return rlRuntime_.phase(); });
  logger().addLogEntry("G1RLQPController_RL_policy_period_s", [this]() { return rlRuntime_.policyStepSize(); });
  logger().addLogEntry("G1RLQPController_RL_update_count", [this]() { return rlRuntime_.policyUpdateCount(); });

  rlRuntime_.addLogObs(*this);

  // Joint torque target of the feet tasks (their wrench targets are logged by the tasks)
  logger().addLogEntry("G1RLQPController_RL_tau_d", [this]() { return tauRL_; });

  // Contact estimation (anchor frame and contact-aware feet tasks)
  const std::array<std::string, 2> sides = {"left", "right"};
  for(size_t i = 0; i < footContacts.size(); ++i)
  {
    const auto prefix = "G1RLQPController_contact_" + sides[i];
    logger().addLogEntry(prefix + "_wrench", [this, i]() { return footContacts[i].wrench; });
    logger().addLogEntry(prefix + "_normalForce", [this, i]() { return footContacts[i].normalForce; });
    logger().addLogEntry(prefix + "_level", [this, i]() { return footContacts[i].level; });
  }
  logger().addLogEntry("G1RLQPController_contact_leftLoadRatio", [this]() { return leftLoadRatio; });
  logger().addLogEntry("G1RLQPController_contact_anchor", [this]() { return contactAnchorTf_; });
  logger().addLogEntry("G1RLQPController_dcmBarrier_active", [this]() { return dcmBarrier.active; });
  logger().addLogEntry("G1RLQPController_dcmBarrier_predictedCoMAcc",
                       [this]() -> Eigen::Vector3d { return dcmBarrier.constraint->predictedCoMAcceleration(); });
  logger().addLogEntry("G1RLQPController_realCoMVel",
                       [this]() -> Eigen::Vector3d { return realRobot().comVelocity(); });
  logger().addLogEntry("G1RLQPController_dcmBarrier_contact_left", [this]() { return dcmBarrier.contacts[0]; });
  logger().addLogEntry("G1RLQPController_dcmBarrier_contact_right", [this]() { return dcmBarrier.contacts[1]; });
  logger().addLogEntry("G1RLQPController_dcmBarrier_region", [this]() { return dcmBarrier.region; });
  logger().addLogEntry("G1RLQPController_dcmBarrier_predictedNormalForces",
                       [this]() -> Eigen::VectorXd { return dcmBarrier.constraint->predictedNormalForces(); });
  logger().addLogEntry("G1RLQPController_contact_left_detected", [this]() { return qpContacts.detected[0]; });
  logger().addLogEntry("G1RLQPController_contact_right_detected", [this]() { return qpContacts.detected[1]; });
  logger().addLogEntry("G1RLQPController_dcmBarrier_dcm",
                       [this]() -> Eigen::Vector2d { return dcmBarrier.constraint->dcm(); });
  logger().addLogEntry("G1RLQPController_dcmBarrier_omega", [this]() { return dcmBarrier.omega; });
  logger().addLogEntry("G1RLQPController_dcmBarrier_minMargin",
                       [this]() { return dcmBarrier.constraint->minMargin(); });
  logger().addLogEntry("G1RLQPController_dcmBarrier_maxSlack",
                       [this]() { return dcmBarrier.active ? dcmBarrier.constraint->slack().maxCoeff() : 0.0; });
  for(size_t i = 0; i < qpContacts.active.size(); ++i)
  {
    const auto prefix = "G1RLQPController_qpContact_" + sides[i];
    logger().addLogEntry(prefix + "_active", [this, i]() { return qpContacts.active[i]; });
    logger().addLogEntry(prefix + "_offset", [this, i]() { return qpContacts.offset[i]; });
    logger().addLogEntry(prefix + "_estimate", [this, i]() { return qpContacts.estimate[i]; });
    logger().addLogEntry(prefix + "_cop", [this, i]() -> const Eigen::Vector2d & { return qpContacts.cop[i]; });
    logger().addLogEntry(prefix + "_frictionRatio", [this, i]() { return qpContacts.frictionRatio[i]; });
  }
}

void G1RLQPController::addGui()
{
  gui()->addElement(
      {"G1RLQPController", "DCM barrier"},
      mc_rtc::gui::Checkbox(
          "Enabled", [this]() { return dcmBarrier.enabled; }, [this]() { dcmBarrier.enabled = !dcmBarrier.enabled; }),
      mc_rtc::gui::Label("Active", [this]() { return dcmBarrier.active; }),
      mc_rtc::gui::Label("Region", [this]() { return dcmBarrier.region; }),
      mc_rtc::gui::Label("Contact model", [this]() { return dcmBarrier.implicitContacts ? "implicit" : "qp"; }),
      mc_rtc::gui::Label("Contacts [left, right]",
                         [this]() { return fmt::format("[{}, {}]", dcmBarrier.contacts[0], dcmBarrier.contacts[1]); }),
      mc_rtc::gui::NumberInput(
          "gamma [1/s]", [this]() { return dcmBarrier.gamma; },
          [this](double v) { dcmBarrier.gamma = std::max(v, 0.0); }),
      mc_rtc::gui::NumberInput(
          "Slack weight", [this]() { return dcmBarrier.constraint->weight(); },
          [this](double v) { dcmBarrier.constraint->weight(v); }),
      mc_rtc::gui::Label("Min margin [m]", [this]() { return dcmBarrier.constraint->minMargin(); }),
      mc_rtc::gui::Polygon("Support polygon", mc_rtc::gui::Color::Green,
                           [this]() -> std::vector<Eigen::Vector3d> { return dcmBarrier.polygon; }),
      mc_rtc::gui::Point3D("DCM", mc_rtc::gui::PointConfig(mc_rtc::gui::Color::Red, 0.03),
                           [this]() -> Eigen::Vector3d
                           {
                             const Eigen::Vector2d xi = dcmBarrier.constraint->dcm();
                             const double z = dcmBarrier.polygon.empty() ? 0.0 : dcmBarrier.polygon.front().z();
                             return {xi.x(), xi.y(), z};
                           }));
  gui()->addElement({"G1RLQPController", "Contacts"},
                    mc_rtc::gui::Label("Left normal force [N]", [this]() { return footContacts[0].normalForce; }),
                    mc_rtc::gui::Label("Right normal force [N]", [this]() { return footContacts[1].normalForce; }),
                    mc_rtc::gui::Label("Left contact level", [this]() { return footContacts[0].level; }),
                    mc_rtc::gui::Label("Right contact level", [this]() { return footContacts[1].level; }),
                    mc_rtc::gui::Label("Left load ratio (anchor)", [this]() { return leftLoadRatio; }),
                    mc_rtc::gui::Checkbox(
                        "QP contacts", [this]() { return qpContacts.enabled; },
                        [this]() { qpContacts.enabled = !qpContacts.enabled; }),
                    mc_rtc::gui::Checkbox(
                        "QP contact force offset", [this]() { return qpContacts.useOffset; },
                        [this]() { qpContacts.useOffset = !qpContacts.useOffset; }),
                    mc_rtc::gui::Label("QP contacts [left, right]", [this]()
                                       { return fmt::format("[{}, {}]", qpContacts.active[0], qpContacts.active[1]); }),
                    mc_rtc::gui::NumberInput(
                        "Force low [N]", [this]() { return contactForceLow_; },
                        [this](double v) { contactForceLow_ = std::min(v, contactForceHigh_ - 1.0); }),
                    mc_rtc::gui::NumberInput(
                        "Force high [N]", [this]() { return contactForceHigh_; },
                        [this](double v) { contactForceHigh_ = std::max(v, contactForceLow_ + 1.0); }));
  gui()->addElement(
      {"G1RLQPController", "Policy"},
      mc_rtc::gui::Label("Current policy", [this]() { return rlRuntime_.currentPolicyName(); }),
      mc_rtc::gui::Label("Current policy folder", [this]() { return rlRuntime_.currentPolicyFolder(); }),
      mc_rtc::gui::Label("Observation convention", [this]() { return rlRuntime_.conventionName(); }),
      mc_rtc::gui::Label("Observation source", [this]() { return rlRuntime_.observationSource(); }),
      mc_rtc::gui::Label("Base body", [this]() { return rlRuntime_.baseBody(); }),
      mc_rtc::gui::Label("Observation size", [this]() { return rlRuntime_.observationSize(); }),
      mc_rtc::gui::Label("Action size", [this]() { return rlRuntime_.actionSize(); }),
      mc_rtc::gui::Label("Controlled action size", [this]() { return rlRuntime_.controlledActionSize(); }),
      mc_rtc::gui::ComboInput(
          "Select policy", rlRuntime_.availablePolicyNames(), [this]() { return rlRuntime_.currentPolicyName(); },
          [this](const std::string & policyName) { rlRuntime_.loadPolicyByName(policyName, *this, torqueJointTask); }),
      mc_rtc::gui::Button("Reload current policy",
                          [this]() { rlRuntime_.reloadCurrentPolicy(*this, torqueJointTask); }));

  gui()->addElement({"G1RLQPController", "PD Gains"},
                    mc_rtc::gui::NumberSlider(
                        "PD Gains Ratio", [this]() { return rlRuntime_.pdGainsRatio(); },
                        [this](double v) { rlRuntime_.setPDGainsRatio(v, torqueJointTask); }, 0.0, 2.0),
                    mc_rtc::gui::Label("Current kp", [this]() { return rlRuntime_.kp(); }),
                    mc_rtc::gui::Label("Current kd", [this]() { return rlRuntime_.kd(); }));

  gui()->addElement(
      {"G1RLQPController", "Control"},
      mc_rtc::gui::Button("Toggle QP Control", [this]() { rlRuntime_.setUseQP(!rlRuntime_.useQP()); }),
      mc_rtc::gui::Label("QP Control", [this]() { return rlRuntime_.useQP() ? "Enforced" : "Bypassed"; }),
      mc_rtc::gui::Button("Toggle print joint limits", [this]() { printLimits_ = !printLimits_; }),
      mc_rtc::gui::Label("Print joint limits", [this]() { return printLimits_ ? "Enabled" : "Disabled"; }),
      mc_rtc::gui::NumberInput(
          "Zeta self-collision", [this]() { return zeta_selfCollision_; },
          [this](double v)
          {
            zeta_selfCollision_ = v;
            updateSelfCollisionConstraints();
          }),
      mc_rtc::gui::NumberInput(
          "Lambda self-collision", [this]() { return lambda_selfCollision_; },
          [this](double v)
          {
            lambda_selfCollision_ = v;
            updateSelfCollisionConstraints();
          }),
      mc_rtc::gui::NumberInput(
          "Zeta joint limits", [this]() { return zeta_jointLimit_; },
          [this](double v)
          {
            zeta_jointLimit_ = v;
            updateDynamicConstraints();
          }),
      mc_rtc::gui::NumberInput(
          "Lambda joint limits", [this]() { return lambda_jointLimit_; },
          [this](double v)
          {
            lambda_jointLimit_ = v;
            updateDynamicConstraints();
          }),
      mc_rtc::gui::NumberInput(
          "Joint velocity limit (fraction of max)", [this]() { return velPercent_; },
          [this](double v)
          {
            velPercent_ = std::min(v, 0.999);
            mc_rtc::log::info("[G1RLQPController] Joint velocity limit fraction set to {}", velPercent_);
            updateDynamicConstraints();
          }),
      mc_rtc::gui::NumberInput(
          "Joint limit stop distance (fraction of range)", [this]() { return dsPercent_; },
          [this](double v)
          {
            dsPercent_ = std::min(v, 0.99);
            diPercent_ = std::min(dsPercent_ * 2.0, 0.999); // Ensure di > ds
            mc_rtc::log::info("[G1RLQPController] ds set to {}", dsPercent_);
            mc_rtc::log::info("[G1RLQPController] di set to {}", diPercent_);
            updateDynamicConstraints();
          }));

  gui()->addElement({"G1RLQPController", "Runtime"},
                    mc_rtc::gui::Label("Controller period [s]", [this]() { return timeStep; }),
                    mc_rtc::gui::Label("Controller rate [Hz]", [this]() { return 1.0 / timeStep; }),
                    mc_rtc::gui::Label("Policy period [s]", [this]() { return rlRuntime_.policyStepSize(); }),
                    mc_rtc::gui::Label("Policy rate [Hz]", [this]() { return rlRuntime_.policyRate(); }),
                    mc_rtc::gui::Label("Policy updates", [this]() { return rlRuntime_.policyUpdateCount(); }),
                    mc_rtc::gui::Label("Phase", [this]() { return rlRuntime_.phase(); }));

  gui()->addElement(
      {"G1RLQPController", "Command"},
      mc_rtc::gui::Button("Toggle Joystick Plugin",
                          [this]()
                          {
                            toggleJoystick = !toggleJoystick;
                            if(toggleJoystick) toggleKeyboard = false;
                          }),
      mc_rtc::gui::Label("Current velocity control mode",
                         [this]()
                         {
                           if(toggleKeyboard) return std::string{"Keyboard"};
                           if(toggleJoystick && controllerAvailable) return std::string{"mc_joystick_plugin"};
                           return std::string{"GUI"};
                         }),
      mc_rtc::gui::Button("Toggle Keyboard",
                          [this]()
                          {
                            toggleKeyboard = !toggleKeyboard;
                            if(toggleKeyboard) toggleJoystick = false;
                          }),
      mc_rtc::gui::Label("Joystick plugin available", [this]() { return controllerAvailable ? "Yes" : "No"; }),
      mc_rtc::gui::Label("Command values", []() { return std::string(" "); }),
      mc_rtc::gui::NumberInput(
          "vx", [this]() { return rlRuntime_.command()(0); }, [this](double v) { rlRuntime_.command()(0) = v; }),
      mc_rtc::gui::NumberInput(
          "vy", [this]() { return rlRuntime_.command()(1); }, [this](double v) { rlRuntime_.command()(1) = v; }),
      mc_rtc::gui::NumberInput(
          "yaw_rate", [this]() { return rlRuntime_.command()(2); }, [this](double v) { rlRuntime_.command()(2) = v; }),
      mc_rtc::gui::Label("Max values", []() { return std::string(" "); }),
      mc_rtc::gui::NumberInput(
          "max_vel_cmd", [this]() { return maxVelCmd; }, [this](double v) { maxVelCmd = v; }),
      mc_rtc::gui::NumberInput(
          "max_yaw_cmd", [this]() { return maxYawCmd; }, [this](double v) { maxYawCmd = v; }));
}

void G1RLQPController::computeLimits()
{
  const double epsilon = 1e-5;

  mc_rbdyn::Robot & real_robot = realRobot(robotName_);

  const std::vector<std::vector<double>> & currentPos = real_robot.q();
  const std::vector<std::vector<double>> & currentVel = real_robot.alpha();
  const std::vector<std::vector<double>> & currentTau = real_robot.jointTorque();

  const std::vector<std::vector<double>> & qLimLower = real_robot.ql();
  const std::vector<std::vector<double>> & qLimUpper = real_robot.qu();

  const std::vector<std::vector<double>> & qDotLimLower = real_robot.vl();
  const std::vector<std::vector<double>> & qDotLimUpper = real_robot.vu();

  const std::vector<std::vector<double>> & tauLimLower = real_robot.tl();
  const std::vector<std::vector<double>> & tauLimUpper = real_robot.tu();

  for(size_t j = 0; j < jointNames.size(); ++j)
  {
    const std::string & joint = jointNames[j];
    const int i = real_robot.jointIndexByName(joint);
    const size_t idx = static_cast<size_t>(i);

    const double ds = dsPercent_ * (qLimUpper[idx][0] - qLimLower[idx][0]);

    const double posLimitUp = qLimUpper[idx][0] - ds;
    const double posLimitLow = qLimLower[idx][0] + ds;

    const double velLimitUp = velPercent_ * qDotLimUpper[idx][0];
    const double velLimitLow = velPercent_ * qDotLimLower[idx][0];

    const double tauLimitUp = tauLimUpper[idx][0];
    const double tauLimitLow = tauLimLower[idx][0];

    if(currentPos[idx][0] > posLimitUp + epsilon)
    {
      mc_rtc::log::warning("[G1RLQPController] Joint {} position upper limit breached: currentPos = {}, limit = {}",
                           joint, currentPos[idx][0], posLimitUp);
    }

    if(currentPos[idx][0] < posLimitLow - epsilon)
    {
      mc_rtc::log::warning("[G1RLQPController] Joint {} position lower limit breached: currentPos = {}, limit = {}",
                           joint, currentPos[idx][0], posLimitLow);
    }

    if(currentVel[idx][0] > velLimitUp + epsilon)
    {
      mc_rtc::log::warning("[G1RLQPController] Joint {} velocity upper limit breached: currentVel = {}, limit = {}",
                           joint, currentVel[idx][0], velLimitUp);
    }

    if(currentVel[idx][0] < velLimitLow - epsilon)
    {
      mc_rtc::log::warning("[G1RLQPController] Joint {} velocity lower limit breached: currentVel = {}, limit = {}",
                           joint, currentVel[idx][0], velLimitLow);
    }

    if(currentTau[idx][0] > tauLimitUp + epsilon)
    {
      mc_rtc::log::warning("[G1RLQPController] Joint {} torque upper limit breached: currentTau = {}, limit = {}",
                           joint, currentTau[idx][0], tauLimitUp);
    }

    if(currentTau[idx][0] < tauLimitLow - epsilon)
    {
      mc_rtc::log::warning("[G1RLQPController] Joint {} torque lower limit breached: currentTau = {}, limit = {}",
                           joint, currentTau[idx][0], tauLimitLow);
    }
  }
}

void G1RLQPController::initializeContactEstimation()
{
  if(config_.has("contact_estimation"))
  {
    const auto c = config_("contact_estimation");
    if(c.has("force_low"))
    {
      contactForceLow_ = c("force_low");
    }
    if(c.has("force_high"))
    {
      contactForceHigh_ = c("force_high");
    }
    if(c.has("pinv_damping"))
    {
      contactPinvDamping_ = c("pinv_damping");
    }
  }
  if(contactForceHigh_ <= contactForceLow_)
  {
    mc_rtc::log::error_and_throw("[G1RLQPController] contact_estimation: force_high ({}) must be > force_low ({})",
                                 contactForceHigh_, contactForceLow_);
  }
  for(auto & fc : footContacts)
  {
    fc = FootContact{};
  }
  leftLoadRatio = 0.5;
}

void G1RLQPController::updateFootContacts()
{
  if(contactIteration_ == iteration_)
  {
    return;
  }
  contactIteration_ = iteration_;

  const auto & rob = robot(); // same state and external torques as the previous knee-torque ratio
  const auto & tauExt = rob.externalTorques();
  const auto & mb = rob.mb();
  const auto & mbc = rob.mbc();

  double sum = 0.0;
  for(size_t i = 0; i < feet.size(); ++i)
  {
    auto & fc = footContacts[i];
    double fn = 0.0;
    if(tauExt.size() == mb.nrDof() && !feet[i].frame.empty())
    {
      const auto & frame = rob.frame(feet[i].frame);
      const auto & legJoints = feet[i].legJoints;
      // Body Jacobian (body frame) restricted to the leg joints: depends on the leg encoders only
      rbd::Jacobian jac(mb, frame.body());
      const Eigen::MatrixXd & Jb = jac.bodyJacobian(mb, mbc);
      Eigen::MatrixXd J(6, static_cast<Eigen::Index>(legJoints.size()));
      Eigen::VectorXd tau(J.cols());
      const auto & path = jac.jointsPath();
      int col = 0;
      Eigen::Index k = 0;
      for(int jIdx : path)
      {
        const int dof = mb.joint(jIdx).dof();
        if(dof == 1)
        {
          J.col(k) = Jb.col(col);
          tau(k) = tauExt(mb.jointPosInDof(jIdx));
          ++k;
        }
        col += dof;
      }
      // tau_ext,leg = J^T f  ->  f = (J J^T + lambda^2 I)^{-1} J tau_ext,leg (body frame, body origin)
      const double l2 = contactPinvDamping_ * contactPinvDamping_;
      const Eigen::Matrix6d A = J * J.transpose() + l2 * Eigen::Matrix6d::Identity();
      const Eigen::Vector6d f = A.ldlt().solve(J * tau);
      // Express it in the foot frame (sole normal = frame z)
      fc.wrench = frame.X_b_f().dualMul(sva::ForceVecd(f));
      fn = std::max(0.0, fc.wrench.force().z());
    }
    fc.normalForce = fn; // no filtering: the contact switch must not be delayed
    fc.level = std::clamp((fc.normalForce - contactForceLow_) / (contactForceHigh_ - contactForceLow_), 0.0, 1.0);
    sum += fc.normalForce;
  }
  // Both feet unloaded (flight, or no external torque estimate): keep the anchor between the feet
  leftLoadRatio = sum > contactForceLow_ ? footContacts[0].normalForce / sum : 0.5;
}

void G1RLQPController::initializeQPContacts()
{
  auto & qc = qpContacts;
  if(config_.has("qp_contacts"))
  {
    const auto c = config_("qp_contacts");
    if(c.has("enabled"))
    {
      qc.enabled = c("enabled");
    }
    if(c.has("surfaces"))
    {
      const std::vector<std::string> surfaces = c("surfaces");
      if(surfaces.size() != 2)
      {
        mc_rtc::log::error_and_throw("[G1RLQPController] qp_contacts: surfaces must hold [left, right]");
      }
      qc.surfaces = {surfaces[0], surfaces[1]};
    }
    if(c.has("env_robot"))
    {
      qc.envRobot = static_cast<std::string>(c("env_robot"));
    }
    if(c.has("env_surface"))
    {
      qc.envSurface = static_cast<std::string>(c("env_surface"));
    }
    if(c.has("friction"))
    {
      qc.friction = c("friction");
    }
    if(c.has("add_force"))
    {
      qc.addForce = c("add_force");
    }
    if(c.has("remove_force"))
    {
      qc.removeForce = c("remove_force");
    }
    if(c.has("offset"))
    {
      qc.useOffset = c("offset");
    }
    if(c.has("cop_margin"))
    {
      qc.copMargin = c("cop_margin");
    }
    if(c.has("cop_keep_margin"))
    {
      qc.copKeepMargin = c("cop_keep_margin");
    }
    if(c.has("friction_margin"))
    {
      qc.frictionMargin = c("friction_margin");
    }
  }
  if(qc.copKeepMargin >= qc.copMargin)
  {
    mc_rtc::log::error_and_throw("[G1RLQPController] qp_contacts: cop_keep_margin ({}) must be < cop_margin ({})",
                                 qc.copKeepMargin, qc.copMargin);
  }
  if(qc.addForce <= qc.removeForce)
  {
    mc_rtc::log::error_and_throw("[G1RLQPController] qp_contacts: add_force ({}) must be > remove_force ({})",
                                 qc.addForce, qc.removeForce);
  }
  for(size_t i = 0; i < qc.surfaces.size(); ++i)
  {
    const auto & name = qc.surfaces[i];
    if(!robot().hasSurface(name))
    {
      mc_rtc::log::error_and_throw("[G1RLQPController] qp_contacts: no surface {} in {}", name, robot().name());
    }
    // Sole bounds in the surface frame (CoP limits of the contact), from the surface points (body frame)
    const sva::PTransformd X_s_b = robot().frame(name).X_b_f().inv();
    qc.copMin[i] = Eigen::Vector2d::Constant(std::numeric_limits<double>::infinity());
    qc.copMax[i] = -qc.copMin[i];
    const mc_rbdyn::Surface & surface = robot().surface(name);
    for(const auto & X_b_p : surface.points())
    {
      const Eigen::Vector2d p = (X_b_p * X_s_b).translation().head<2>();
      qc.copMin[i] = qc.copMin[i].cwiseMin(p);
      qc.copMax[i] = qc.copMax[i].cwiseMax(p);
    }
    mc_rtc::log::info("[G1RLQPController] qp_contacts: {} sole x [{:.3f}, {:.3f}] y [{:.3f}, {:.3f}]", name,
                      qc.copMin[i].x(), qc.copMax[i].x(), qc.copMin[i].y(), qc.copMax[i].y());
  }
  // The kinematic contact constraint comes from the configuration (constraints: type contact, acceleration)
  bool hasContactConstraint = false;
  for(const auto & c : config_("constraints", std::vector<mc_rtc::Configuration>{}))
  {
    if(c.has("type") && static_cast<std::string>(c("type")) == "contact")
    {
      hasContactConstraint = true;
    }
  }
  if(!hasContactConstraint)
  {
    mc_rtc::log::warning("[G1RLQPController] qp_contacts: no contact constraint in the configuration, the QP contact "
                         "forces would act as free actuators (add constraints: [{{type: contact, contactType: "
                         "acceleration}}])");
  }
  mc_rtc::log::info("[G1RLQPController] QP foot contacts {} (add > {} N, remove < {} N, offset {})",
                    qc.enabled ? "enabled" : "disabled", qc.addForce, qc.removeForce, qc.useOffset);
}

void G1RLQPController::updateQPContacts()
{
  auto & qc = qpContacts;
  // Contact wrench estimate in each surface frame (leg-joint estimate, foot frame -> body frame -> surface frame)
  for(size_t i = 0; i < qc.active.size(); ++i)
  {
    if(feet[i].frame.empty())
    {
      qc.estimate[i] = sva::ForceVecd::Zero();
      continue;
    }
    const auto & footFrame = robot().frame(feet[i].frame);
    const sva::ForceVecd wBody = footFrame.X_b_f().transMul(footContacts[i].wrench);
    qc.estimate[i] = robot().frame(qc.surfaces[i]).X_b_f().dualMul(wBody);
  }

  // A flat sole contact is kept while the estimated wrench is in its contact wrench cone: normal force, CoP in the
  // sole and friction. Outside of it the foot is rolling (heel/toe) or slipping and a fixed contact (zero
  // acceleration, CoP in the sole) would fight the motion: the foot goes back to the model without QP contact.
  bool changed = false;
  for(size_t i = 0; i < qc.active.size(); ++i)
  {
    const auto & w = qc.estimate[i];
    const double fz = w.force().z();
    qc.cop[i] = fz > 1e-6 ? Eigen::Vector2d(-w.couple().y() / fz, w.couple().x() / fz) : Eigen::Vector2d::Zero();
    qc.frictionRatio[i] = fz > 1e-6 ? w.force().head<2>().norm() / fz : std::numeric_limits<double>::infinity();
    auto inSole = [&](double margin)
    {
      return qc.cop[i].x() > qc.copMin[i].x() + margin && qc.cop[i].x() < qc.copMax[i].x() - margin
             && qc.cop[i].y() > qc.copMin[i].y() + margin && qc.cop[i].y() < qc.copMax[i].y() - margin;
    };
    const bool keep = fz > qc.removeForce && inSole(qc.copKeepMargin) && qc.frictionRatio[i] < qc.friction;
    const bool add = fz > qc.addForce && inSole(qc.copMargin) && qc.frictionRatio[i] < qc.frictionMargin * qc.friction;
    // Contact detection (used by the QP contacts and the implicit DCM barrier contact model)
    qc.detected[i] = qc.detected[i] ? keep : add;
    const bool want = qc.enabled && qc.detected[i];
    if(want == qc.active[i])
    {
      continue;
    }
    if(want)
    {
      addContact({robot().name(), qc.envRobot, qc.surfaces[i], qc.envSurface, qc.friction});
    }
    else
    {
      removeContact({robot().name(), qc.envRobot, qc.surfaces[i], qc.envSurface});
    }
    qc.active[i] = want;
    changed = true;
  }
  // Apply the contact changes now so that the offsets below reach the contacts solved in this iteration
  if(changed)
  {
    updateContacts();
  }

  auto & dyn = dynamicsConstraint->dynamicFunction();
  for(size_t i = 0; i < qc.active.size(); ++i)
  {
    qc.offset[i] = qc.active[i] && qc.useOffset ? qc.estimate[i] : sva::ForceVecd::Zero();
    if(qc.active[i])
    {
      dyn.contactForceOffset(robot().frame(qc.surfaces[i]), qc.offset[i]);
    }
  }
}

void StateOverrides::configure(const mc_rtc::Configuration & config)
{
  if(config.has("qpContacts"))
  {
    qpContacts_ = static_cast<bool>(config("qpContacts"));
  }
  if(config.has("qpContactOffset"))
  {
    qpContactOffset_ = static_cast<bool>(config("qpContactOffset"));
  }
  if(config.has("dcmBarrier"))
  {
    dcmBarrier_ = static_cast<bool>(config("dcmBarrier"));
  }
}

void StateOverrides::apply(G1RLQPController & ctl, const std::string & state)
{
  prevQPContacts_ = ctl.qpContacts.enabled;
  prevQPContactOffset_ = ctl.qpContacts.useOffset;
  prevDCMBarrier_ = ctl.dcmBarrier.enabled;
  if(qpContacts_)
  {
    ctl.qpContacts.enabled = *qpContacts_;
  }
  if(qpContactOffset_)
  {
    ctl.qpContacts.useOffset = *qpContactOffset_;
  }
  if(dcmBarrier_)
  {
    ctl.dcmBarrier.enabled = *dcmBarrier_;
  }
  mc_rtc::log::info("[{}] QP foot contacts {}, contact force offset {}, DCM barrier {} ({} contact model)", state,
                    ctl.qpContacts.enabled, ctl.qpContacts.useOffset, ctl.dcmBarrier.enabled,
                    ctl.dcmBarrier.implicitContacts ? "implicit" : "qp");
}

void StateOverrides::restore(G1RLQPController & ctl)
{
  if(qpContacts_)
  {
    ctl.qpContacts.enabled = prevQPContacts_;
  }
  if(qpContactOffset_)
  {
    ctl.qpContacts.useOffset = prevQPContactOffset_;
  }
  if(dcmBarrier_)
  {
    ctl.dcmBarrier.enabled = prevDCMBarrier_;
  }
}

void G1RLQPController::initializeDCMBarrier()
{
  auto & db = dcmBarrier;
  if(config_.has("dcm_barrier"))
  {
    const auto c = config_("dcm_barrier");
    if(c.has("enabled"))
    {
      db.enabled = c("enabled");
    }
    if(c.has("gamma"))
    {
      db.gamma = c("gamma");
    }
    if(c.has("weight"))
    {
      db.weight = c("weight");
    }
    if(c.has("contact_model"))
    {
      const std::string model = c("contact_model");
      if(model == "implicit")
      {
        db.implicitContacts = true;
      }
      else if(model == "qp")
      {
        db.implicitContacts = false;
      }
      else
      {
        mc_rtc::log::error_and_throw("[G1RLQPController] dcm_barrier: contact_model must be implicit or qp");
      }
    }
    if(c.has("single_support"))
    {
      const std::string ss = c("single_support");
      using SS = DCMBarrier::SingleSupport;
      if(ss == "capture")
      {
        db.singleSupport = SS::Capture;
      }
      else if(ss == "support")
      {
        db.singleSupport = SS::Support;
      }
      else if(ss == "none")
      {
        db.singleSupport = SS::None;
      }
      else
      {
        mc_rtc::log::error_and_throw("[G1RLQPController] dcm_barrier: single_support must be capture, support or none");
      }
    }
    if(c.has("step_reach"))
    {
      const auto r = c("step_reach");
      if(r.has("forward"))
      {
        db.reachForward = r("forward");
      }
      if(r.has("backward"))
      {
        db.reachBackward = r("backward");
      }
      if(r.has("outward"))
      {
        db.reachOutward = r("outward");
      }
      if(r.has("inward"))
      {
        db.reachInward = r("inward");
      }
    }
    if(c.has("min_step_time"))
    {
      db.minStepTime = c("min_step_time");
    }
    if(c.has("min_com_height"))
    {
      db.minCoMHeight = c("min_com_height");
    }
    if(c.has("max_violation"))
    {
      db.maxViolation = c("max_violation");
    }
    if(c.has("standing_only"))
    {
      db.standingOnly = c("standing_only");
    }
    if(c.has("standing_command"))
    {
      db.standingCommand = c("standing_command");
    }
    if(c.has("standing_delay"))
    {
      db.standingDelay = c("standing_delay");
    }
    if(c.has("contact"))
    {
      const auto cc = c("contact");
      if(cc.has("add_force"))
      {
        db.contactAddForce = cc("add_force");
      }
      if(cc.has("keep_force"))
      {
        db.contactKeepForce = cc("keep_force");
      }
      if(cc.has("height"))
      {
        db.contactHeight = cc("height");
      }
      if(cc.has("velocity"))
      {
        db.contactVelocity = cc("velocity");
      }
    }
  }
  // Always in the solver (inactive without support polygon) so that it can be enabled at runtime
  if(db.implicitContacts)
  {
    // Contact-consistent dynamics of the detected feet contacts inside the barrier: no contact in the QP
    std::vector<const mc_rbdyn::RobotFrame *> frames;
    for(const auto & s : qpContacts.surfaces)
    {
      frames.push_back(&robot().frame(s));
    }
    db.constraint = std::make_shared<mc_solver::DCMBarrierConstraint>(robots(), robot().robotIndex(), frames, db.gamma,
                                                                      db.weight, 16);
    // Unilaterality rows: the correction of the RL torque cannot make a foot pull on the ground
    db.constraint->referenceTorque(&tauRL_);
  }
  else
  {
    db.constraint =
        std::make_shared<mc_solver::DCMBarrierConstraint>(robots(), robot().robotIndex(), db.gamma, db.weight, 16);
  }
  solver().addConstraintSet(*db.constraint);
  using SS = DCMBarrier::SingleSupport;
  mc_rtc::log::info("[G1RLQPController] DCM barrier {} (contact model {}, gamma {}, {} ({}), single support {})",
                    db.enabled ? "enabled" : "disabled", db.implicitContacts ? "implicit" : "qp", db.gamma,
                    db.constraint->soft() ? "soft" : "hard", db.weight,
                    db.singleSupport == SS::Capture ? "capture"
                                                    : (db.singleSupport == SS::Support ? "support" : "none"));
}

namespace
{
/** Convex hull (Andrew's monotone chain), counter-clockwise, no repeated last point */
std::vector<Eigen::Vector2d> convexHull(std::vector<Eigen::Vector2d> pts)
{
  std::sort(pts.begin(), pts.end(),
            [](const Eigen::Vector2d & a, const Eigen::Vector2d & b)
            { return a.x() < b.x() || (a.x() == b.x() && a.y() < b.y()); });
  if(pts.size() < 3)
  {
    return pts;
  }
  auto cross = [](const Eigen::Vector2d & o, const Eigen::Vector2d & a, const Eigen::Vector2d & b)
  { return (a.x() - o.x()) * (b.y() - o.y()) - (a.y() - o.y()) * (b.x() - o.x()); };
  std::vector<Eigen::Vector2d> hull(2 * pts.size());
  size_t k = 0;
  for(size_t i = 0; i < pts.size(); ++i)
  {
    while(k >= 2 && cross(hull[k - 2], hull[k - 1], pts[i]) <= 1e-9)
    {
      --k;
    }
    hull[k++] = pts[i];
  }
  for(size_t i = pts.size() - 1, t = k + 1; i > 0; --i)
  {
    while(k >= t && cross(hull[k - 2], hull[k - 1], pts[i - 1]) <= 1e-9)
    {
      --k;
    }
    hull[k++] = pts[i - 1];
  }
  hull.resize(k - 1);
  return hull;
}
} // namespace

void G1RLQPController::updateDCMBarrier()
{
  auto & db = dcmBarrier;
  const auto & qc = qpContacts;
  using SS = DCMBarrier::SingleSupport;

  // Sole corners of both feet in the world
  std::array<std::vector<Eigen::Vector3d>, 2> soles;
  std::array<double, 2> soleZ = {0.0, 0.0};
  for(size_t i = 0; i < soles.size(); ++i)
  {
    const mc_rbdyn::Surface & surface = robot().surface(qc.surfaces[i]);
    const sva::PTransformd & X_0_b = robot().bodyPosW(surface.bodyName());
    soleZ[i] = std::numeric_limits<double>::infinity();
    for(const auto & X_b_p : surface.points())
    {
      soles[i].push_back((X_b_p * X_0_b).translation());
      soleZ[i] = std::min(soleZ[i], soles[i].back().z());
    }
  }

  // Feet in contact for the barrier
  if(db.implicitContacts)
  {
    const double zLowest = std::min(soleZ[0], soleZ[1]);
    for(size_t i = 0; i < db.contacts.size(); ++i)
    {
      const double fn = footContacts[i].normalForce;
      const double speed = robot().frame(qc.surfaces[i]).velocity().linear().norm();
      const bool onGround = soleZ[i] - zLowest < db.contactHeight && speed < db.contactVelocity;
      db.contacts[i] = db.contacts[i] ? (fn > db.contactKeepForce || onGround) : fn > db.contactAddForce;
    }
  }
  else
  {
    db.contacts = qc.active;
  }

  const int nContacts = static_cast<int>(db.contacts[0]) + static_cast<int>(db.contacts[1]);
  const bool single = nContacts == 1;
  db.active = db.enabled && (nContacts == 2 || (single && db.singleSupport != SS::None));
  db.polygon.clear();
  if(rlRuntime_.command().norm() > db.standingCommand)
  {
    db.standingTime = 0.0;
  }
  else
  {
    db.standingTime += solver().dt();
  }
  if(db.active && db.standingOnly && db.standingTime < db.standingDelay)
  {
    db.active = false;
    db.region = "walking";
    db.constraint->disable();
    return;
  }
  if(!db.active)
  {
    db.region = "off";
    db.constraint->disable();
    return;
  }

  // Region: hull of the soles in contact; with the capture option every sole in contact is enlarged by its one-step
  // capture region, in single AND double support (from double support the robot can step with either foot). The region
  // then only grows at a touchdown and only shrinks at a liftoff: a touchdown never puts the DCM outside the region.
  const bool capture = db.singleSupport == SS::Capture;
  double zGround = 0.0;
  int nPts = 0;
  for(size_t i = 0; i < soles.size(); ++i)
  {
    if(!db.contacts[i])
    {
      continue;
    }
    for(const auto & p : soles[i])
    {
      zGround += p.z();
      ++nPts;
    }
  }
  zGround /= std::max(nPts, 1);
  const double height = robot().com().z() - zGround;
  if(height < db.minCoMHeight)
  {
    // Fallen (or legs folded): no meaningful DCM to keep in the soles
    db.active = false;
    db.region = "fallen";
    db.constraint->disable();
    return;
  }
  db.omega = std::sqrt(9.81 / height);
  // One-step capturability: after a step of duration T the DCM is at p + (xi - p) e^(omega T); it can be captured if
  // that point is within the step reach of the stance foot: xi in stance + reach * e^(-omega T)
  const double scale = std::exp(-db.omega * db.minStepTime);
  std::vector<Eigen::Vector2d> pts;
  for(size_t i = 0; i < soles.size(); ++i)
  {
    if(!db.contacts[i])
    {
      continue;
    }
    if(!capture)
    {
      for(const auto & p : soles[i])
      {
        pts.emplace_back(p.head<2>());
      }
      continue;
    }
    // Outward is +y for the left foot (index 0) and -y for the right foot, in the foot frame
    const bool left = i == 0;
    const double yMax = scale * (left ? db.reachOutward : db.reachInward);
    const double yMin = -scale * (left ? db.reachInward : db.reachOutward);
    const Eigen::Matrix3d R_0_f = robot().frame(qc.surfaces[i]).position().rotation().transpose(); // frame->world
    for(const auto & p : soles[i])
    {
      for(double dx : {scale * db.reachForward, -scale * db.reachBackward})
      {
        for(double dy : {yMax, yMin})
        {
          pts.emplace_back(p.head<2>() + (R_0_f * Eigen::Vector3d(dx, dy, 0.0)).head<2>());
        }
      }
    }
  }
  if(capture)
  {
    db.region = single ? "capture" : "double_capture";
  }
  else
  {
    db.region = single ? "stance" : "double";
  }
  const auto hull = convexHull(pts);
  db.constraint->gamma(db.gamma);
  db.constraint->activeContacts({db.contacts[0], db.contacts[1]});
  if(db.implicitContacts)
  {
    // Vertical contact forces already in tau_ext (leg estimate, foot frame -> world)
    Eigen::VectorXd fz(2);
    for(size_t i = 0; i < 2; ++i)
    {
      const auto & footFrame = robot().frame(feet[i].frame);
      fz(static_cast<Eigen::Index>(i)) =
          (footFrame.position().rotation().transpose() * footContacts[i].wrench.force()).z();
    }
    db.constraint->normalForceOffsets(fz);
  }
  db.constraint->supportPolygon(hull, db.omega);
  if(db.constraint->minMargin() < -db.maxViolation)
  {
    // DCM far outside the (capture) region: not capturable, the barrier can only ask for an impossible recovery (huge
    // slack, ill-conditioned QP) and distort the policy: leave it to the policy
    db.active = false;
    db.region = "uncapturable";
    db.constraint->disable();
    return;
  }
  for(const auto & v : hull)
  {
    db.polygon.emplace_back(v.x(), v.y(), zGround);
  }
}

std::pair<sva::PTransformd, Eigen::Vector3d> G1RLQPController::createContactAnchor(const mc_rbdyn::Robot & anchorRobot)
{
  updateFootContacts();
  const auto & frameL = feet[0].frame.empty() ? std::string("left_ankle_roll_link") : feet[0].frame;
  const auto & frameR = feet[1].frame.empty() ? std::string("right_ankle_roll_link") : feet[1].frame;
  const auto & fL = anchorRobot.frame(frameL);
  const auto & fR = anchorRobot.frame(frameR);

  const double rho = leftLoadRatio; // same per-foot normal forces as the contact-aware feet tasks
  const Eigen::Vector3d anchor = rho * fL.position().translation() + (1 - rho) * fR.position().translation();
  const Eigen::Vector3d anchorVel = rho * fL.velocity().linear() + (1 - rho) * fR.velocity().linear();
  contactAnchorTf_ = sva::PTransformd(Eigen::Matrix3d::Identity(), anchor);
  return {contactAnchorTf_, anchorVel};
}

void G1RLQPController::updateDynamicConstraints()
{
  solver().removeConstraintSet(dynamicsConstraint);
  dynamicsConstraint = mc_rtc::unique_ptr<mc_solver::DynamicsConstraint>(new mc_solver::DynamicsConstraint(
      robots(), 0, {diPercent_, dsPercent_, 0.0, zeta_jointLimit_, lambda_jointLimit_}, velPercent_, true));
  solver().addConstraintSet(dynamicsConstraint);
}

void G1RLQPController::updateSelfCollisionConstraints()
{
  selfCollisionConstraint->setCollisionsDampers(solver(), {zeta_selfCollision_, lambda_selfCollision_});
}

void G1RLQPController::updateConstraints()
{
  updateSelfCollisionConstraints();
  updateDynamicConstraints();
}
