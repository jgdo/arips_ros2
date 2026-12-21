#include "collision.hpp"
#include <nav2_smac_planner/smac_planner_lattice.hpp>
#include <pluginlib/class_list_macros.hpp>

namespace arips_controller
{
class PreciseLattice : public nav2_smac_planner::SmacPlannerLattice
{
  using Stamped = geometry_msgs::msg::PoseStamped;

  static Pose planar(const Stamped & p)
  {
    return {p.pose.position.x, p.pose.position.y, tf2::getYaw(p.pose.orientation)};
  }

public:
  nav_msgs::msg::Path createPlan(
    const Stamped & start, const Stamped & goal, const std::vector<Stamped> & via,
    std::function<bool()> canceled) override
  {
    auto plan = nav2_smac_planner::SmacPlannerLattice::createPlan(start, goal, via, canceled);
    auto & points = plan.poses;
    if (points.empty()) {
      return plan;
    }
    // Distribute sub-cell corrections over arc length. Equal positions in a
    // pivot get the same translation, so the tracker still recognizes a turn.
    std::vector<double> length(points.size());
    for (size_t i = 1; i < points.size(); ++i) {
      auto a = planar(points[i-1]), b = planar(points[i]);
      length[i] = length[i-1] + std::hypot(a.x - b.x, a.y - b.y);
    }
    const auto a = planar(start), b = planar(goal);
    const auto first = planar(points.front()), last = planar(points.back());
    if (length.back() < 1e-4) {
      // The lattice collapses in-cell translations to a single pose.
      points = {start, goal};
    } else {
      for (size_t i = 0; i < points.size(); ++i) {
        const double t = length[i] / length.back();
        points[i].pose.position.x += std::lerp(a.x - first.x, b.x - last.x, t);
        points[i].pose.position.y += std::lerp(a.y - first.y, b.y - last.y, t);
      }
      points.front().pose = start.pose;
      points.back().pose = goal.pose;
    }

    auto footprint = _costmap_ros->getRobotFootprint();
    std::lock_guard lock(*_costmap->getMutex());
    FootprintCheck blocked(*_costmap, footprint, {});
    Pose previous = a;
    for (const auto & point : points) {
      if (canceled()) {
        throw nav2_core::PlannerCancelled("Planning canceled during endpoint validation");
      }
      const auto pose = planar(point);
      const auto travel = std::hypot(pose.x - previous.x, pose.y - previous.y) +
        0.35 * std::abs(angle(pose.yaw - previous.yaw));
      const int count = std::max(1, static_cast<int>(std::ceil(2 * travel / _costmap->getResolution())));
      for (int j = 1; j <= count; ++j) {
        if (blocked(interpolate(previous, pose, double(j) / count))) {
          throw nav2_core::NoValidPathCouldBeFound("Adjusted lattice path intersects obstacle");
        }
      }
      previous = pose;
    }
    return plan;
  }
};
}  // namespace arips_controller

PLUGINLIB_EXPORT_CLASS(arips_controller::PreciseLattice, nav2_core::GlobalPlanner)
