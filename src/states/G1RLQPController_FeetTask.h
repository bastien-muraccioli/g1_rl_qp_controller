#pragma once

#include <mc_control/fsm/State.h>
#include <mc_tasks/TrajectoryTaskGeneric.h>

#include <G1RLQPController.h>

#include <memory>
#include <string>
#include <vector>

/**
 * RL state with a Cartesian task at each foot (see FootTasks in G1RLQPController.h).
 *
 * Configuration:
 *  - task: WrenchTask | StaticWrenchTask | ContactBlend
 *    ContactBlend keeps both tasks at each foot and blends their weights with the foot contact level c in [0, 1]
 *    (G1RLQPController::footContacts): StaticWrenchTask W max(c, minRatio), WrenchTask W max(1 - c, minRatio)
 *  - qpContacts, qpContactOffset, compensateExtTorques: optional controller settings for this state (see
 * StateOverrides)
 *  - minRatio: weight floor of the blended tasks, as a fraction of W (default 1e-3)
 * The TorqueJointTask keeps every joint with a lower weight than the feet tasks (set when the tasks are created).
 *  - resetPolicy: reset the policy history when the state starts (default false: seamless switch)
 */
struct G1RLQPController_FeetTask : mc_control::fsm::State
{
  void configure(const mc_rtc::Configuration & config) override;
  void start(mc_control::fsm::Controller & ctl) override;
  bool run(mc_control::fsm::Controller & ctl) override;
  void teardown(mc_control::fsm::Controller & ctl) override;

private:
  enum class Task
  {
    Wrench,
    StaticWrench,
    ContactBlend
  };
  std::string taskName_ = "WrenchTask";
  Task task_ = Task::Wrench;
  bool resetPolicy_ = false;
  double minRatio_ = 1e-3;
  StateOverrides overrides_; // qpContacts, qpContactOffset, compensateExtTorques

  /** Tasks of one foot used by this state (both of them in ContactBlend) */
  std::vector<std::shared_ptr<mc_tasks::TrajectoryTaskGeneric>> footTasks(mc_control::fsm::Controller & ctl,
                                                                          size_t foot) const;
  void updateBlendWeights(mc_control::fsm::Controller & ctl) const;
};
