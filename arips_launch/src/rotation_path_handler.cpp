#include <cmath>
#include <mutex>

#include "nav2_controller/plugins/feasible_path_handler.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace arips_launch
{
// Lyrical's feasible handler stops at the pose *before* a rotation. Make the
// co-located exit pose a separate target before exposing the next drive.
class RotationPathHandler : public nav2_controller::FeasiblePathHandler
{
public:
  nav_msgs::msg::Path transformLocalPlan(
    const nav2_core::PathIterator & start, const nav2_core::PathIterator & end) override
  {
    const auto previous_size = global_plan_.poses.size();
    const auto entry = global_plan_up_to_constraint_.poses.back().pose.position;
    auto local = FeasiblePathHandler::transformLocalPlan(start, end);

    std::lock_guard<std::mutex> lock(mutex_);
    auto & segment = global_plan_up_to_constraint_.poses;
    if (enforce_path_rotation_ && global_plan_.poses.size() < previous_size &&
      segment.size() > 1)
    {
      const auto & exit = segment.front().pose.position;
      if (std::hypot(exit.x - entry.x, exit.y - entry.y) < 1e-4) {
        // Reuse the base handler's XY and yaw checks and pruning logic.
        segment.resize(1);
        constraint_locale_ = 1;
      }
    }
    return local;
  }
};
}  // namespace arips_launch

PLUGINLIB_EXPORT_CLASS(arips_launch::RotationPathHandler, nav2_core::PathHandler)
