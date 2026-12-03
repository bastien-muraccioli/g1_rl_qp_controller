#include "G1RLQPController_Initial.h"

#include <G1RLQPController.h>

void G1RLQPController_Initial::configure(const mc_rtc::Configuration & config)
{
  overrides_.configure(config);
}

void G1RLQPController_Initial::start(mc_control::fsm::Controller & ctl_)
{
  auto & ctl = static_cast<G1RLQPController &>(ctl_);
  ctl.rlStateRunner.start(ctl, "RL_State");
  overrides_.apply(ctl, name());
}

bool G1RLQPController_Initial::run(mc_control::fsm::Controller & ctl_)
{
  auto & ctl = static_cast<G1RLQPController &>(ctl_);
  ctl.rlStateRunner.run(ctl);
  ctl.torqueJointTask->setPosTarget(ctl.rlRuntime().q_rl());
  ctl.updateFeetTargets(); // tau_RL: reference torque of the DCM barrier
  return false;
}

void G1RLQPController_Initial::teardown(mc_control::fsm::Controller & ctl_)
{
  auto & ctl = static_cast<G1RLQPController &>(ctl_);
  ctl.rlStateRunner.teardown(ctl);
  overrides_.restore(ctl);
}

EXPORT_SINGLE_STATE("G1RLQPController_Initial", G1RLQPController_Initial)
