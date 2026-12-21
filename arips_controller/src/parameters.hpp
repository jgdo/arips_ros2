#pragma once

#include "motion.hpp"
#include <mutex>
#include <rclcpp/parameter.hpp>
#include <string>
#include <type_traits>

namespace arips_controller
{
struct Settings
{
  Limits limits;
  Rollout rollout;
  int64_t close_threshold = 0;
  double latency = 0.05, timeout = 0.5, width = 0.40, indicator_time = 0.5;
  double frequency = 20.0;
  bool diagnostics = false;

  // Use one binding for initial declaration, validation and live updates.
  template<class Visit>
  void visit(const std::string & prefix, Visit field)
  {
    field(prefix + "max_vel", limits.speed);
    field(prefix + "lin_decelleration", limits.deceleration);
    field(prefix + "min_vel", limits.min_speed);
    field(prefix + "goal_crawl_distance", limits.goal_crawl_distance);
    field(prefix + "segment_end_crawl_distance", limits.segment_end_crawl_distance);
    field(prefix + "max_rot_vel", limits.rotation);
    field(prefix + "max_centrifugal_accel", limits.centrifugal);
    field(prefix + "lookahead_dist", limits.lookahead);
    field(prefix + "lookahead_dist_close_obstacle", rollout.close_lookahead);
    field(prefix + "close_obstacle_cost_threshold", close_threshold);
    field(prefix + "segment_xy_tolerance", limits.xy);
    field(prefix + "segment_yaw_tolerance", limits.yaw);
    field(prefix + "control_latency", latency);
    field(prefix + "data_timeout", timeout);
    field(prefix + "wheel_distance", width);
    field(prefix + "speed_indicator_lookahead_time", indicator_time);
    field(prefix + "collision_lookahead_time", rollout.horizon);
    field(prefix + "lookahead_collision_halfing", rollout.halvings);
    field(prefix + "enable_diagnostics", diagnostics);
    field("controller_frequency", frequency);
  }
};

class Parameters
{
  std::mutex mutex_;
  Settings current_;
  const std::string prefix_;
  double speed_limit_ = 0;
  bool percentage_ = false;

public:
  explicit Parameters(const std::string & name) : prefix_(name + ".") {}

  // Validation is side-effect free. Only commit after all node callbacks accept the batch.
  std::string update(const std::vector<rclcpp::Parameter> & changes, bool commit)
  {
    std::lock_guard lock(mutex_);
    auto next = current_;
    std::string error;
    next.visit(prefix_, [&](const std::string & key, auto & value) {
        for (const auto & change : changes) {
          if (change.get_name() != key) {
            continue;
          }
          if (change.get_type() != rclcpp::ParameterValue(value).get_type()) {
            error = key + " has the wrong type";
            return;
          }
          using T = std::decay_t<decltype(value)>;
          value = change.get_value<T>();
          if constexpr (std::is_same_v<T, double>) {
            const bool zero_allowed = key == prefix_ + "control_latency" ||
              key == prefix_ + "goal_crawl_distance" || key == prefix_ + "segment_end_crawl_distance";
            if (!std::isfinite(value) || value < 0 || (!zero_allowed && value == 0)) {
              error = key + (zero_allowed ? " must be finite and >= 0" : " must be finite and > 0");
            }
          } else if constexpr (std::is_same_v<T, int64_t>) {
            if (value < 0 || (key == prefix_ + "close_obstacle_cost_threshold" && value > 255)) {
              error = key + " is out of range";
            }
          }
        }
      });
    if (commit && error.empty()) {
      next.rollout.period = 1.0 / next.frequency;
      current_ = next;
    }
    return error;
  }

  void setSpeedLimit(double value, bool percentage)
  {
    std::lock_guard lock(mutex_);
    speed_limit_ = value;
    percentage_ = percentage;
  }

  Settings snapshot()
  {
    std::lock_guard lock(mutex_);
    auto settings = current_;
    // Reapply the external limit against the latest max_vel, including percentage limits.
    const double cap = percentage_ ? settings.limits.speed * speed_limit_ / 100 : speed_limit_;
    if (cap > 0 && cap < settings.limits.speed) {
      settings.limits.speed = cap;
      settings.limits.speed_source = "nav2_speed_limit";
    }
    return settings;
  }
};
}  // namespace arips_controller
