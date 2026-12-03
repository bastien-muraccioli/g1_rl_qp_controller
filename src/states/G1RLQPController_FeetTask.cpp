#include "G1RLQPController_FeetTask.h"

#include <G1RLQPController.h>

#include <algorithm>

void G1RLQPController_FeetTask::configure(const mc_rtc::Configuration & config)
{
  config("task", taskName_);
  config("resetPolicy", resetPolicy_);
  config("minRatio", minRatio_);
  overrides_.configure(config);
  if(taskName_ == "WrenchTask")
  {
    task_ = Task::Wrench;
  }
  else if(taskName_ == "StaticWrenchTask")
  {
    task_ = Task::StaticWrench;
  }
  else if(taskName_ == "ContactBlend")
  {
    task_ = Task::ContactBlend;
  }
  else
  {
    mc_rtc::log::error_and_throw("[{}] Unknown feet task {} (WrenchTask, StaticWrenchTask, ContactBlend)", name(),
                                 taskName_);
  }
  minRatio_ = std::clamp(minRatio_, 0.0, 1.0);
}

std::vector<std::shared_ptr<mc_tasks::TrajectoryTaskGeneric>> G1RLQPController_FeetTask::footTasks(
    mc_control::fsm::Controller & ctl_,
    size_t foot) const
{
  auto & f = static_cast<G1RLQPController &>(ctl_).feet[foot];
  switch(task_)
  {
    case Task::Wrench:
      return {f.wrenchTask};
    case Task::StaticWrench:
      return {f.staticWrenchTask};
    case Task::ContactBlend:
      return {f.staticWrenchTask, f.wrenchTask};
  }
  return {};
}

void G1RLQPController_FeetTask::updateBlendWeights(mc_control::fsm::Controller & ctl_) const
{
  auto & ctl = static_cast<G1RLQPController &>(ctl_);
  const double W = ctl.feetTasksWeight;
  for(size_t i = 0; i < ctl.feet.size(); ++i)
  {
    // Stance (c = 1): static wrench transmission, base held by the contact. Swing (c = 0): dynamically consistent.
    const double c = ctl.footContacts[i].level;
    ctl.feet[i].staticWrenchTask->weight(W * std::max(c, minRatio_));
    ctl.feet[i].wrenchTask->weight(W * std::max(1.0 - c, minRatio_));
  }
}

void G1RLQPController_FeetTask::start(mc_control::fsm::Controller & ctl_)
{
  auto & ctl = static_cast<G1RLQPController &>(ctl_);
  ctl.rlStateRunner.start(ctl, name(), resetPolicy_);
  overrides_.apply(ctl, name());
  ctl.torqueJointTask->setPosTarget(ctl.rlRuntime().q_rl());
  ctl.updateFeetTargets();
  if(task_ == Task::ContactBlend)
  {
    updateBlendWeights(ctl);
  }
  for(size_t i = 0; i < ctl.feet.size(); ++i)
  {
    for(auto & t : footTasks(ctl, i))
    {
      if(task_ != Task::ContactBlend)
      {
        t->weight(ctl.feetTasksWeight);
      } // restore after a ContactBlend state
      t->reset();
      ctl.solver().addTask(t);
    }
  }
  mc_rtc::log::info("[{}] {} at the feet (weight {}), TorqueJointTask on every joint (weight {})", name(), taskName_,
                    ctl.feetTasksWeight, ctl.torqueJointTask->weight());
}

bool G1RLQPController_FeetTask::run(mc_control::fsm::Controller & ctl_)
{
  auto & ctl = static_cast<G1RLQPController &>(ctl_);
  ctl.rlStateRunner.run(ctl);
  ctl.torqueJointTask->setPosTarget(ctl.rlRuntime().q_rl());
  ctl.updateFeetTargets();
  if(task_ == Task::ContactBlend)
  {
    updateBlendWeights(ctl);
  }
  for(auto & foot : ctl.feet)
  {
    if(task_ != Task::StaticWrench)
    {
      foot.wrenchTask->targetTorque(ctl.tauRL());
    }
    if(task_ != Task::Wrench)
    {
      foot.staticWrenchTask->targetTorque(ctl.tauRL());
    }
  }
  return false;
}

void G1RLQPController_FeetTask::teardown(mc_control::fsm::Controller & ctl_)
{
  auto & ctl = static_cast<G1RLQPController &>(ctl_);
  for(size_t i = 0; i < ctl.feet.size(); ++i)
  {
    for(auto & t : footTasks(ctl, i))
    {
      ctl.solver().removeTask(t);
    }
  }
  ctl.rlStateRunner.teardown(ctl);
  overrides_.restore(ctl);
}

EXPORT_SINGLE_STATE("G1RLQPController_FeetTask", G1RLQPController_FeetTask)
