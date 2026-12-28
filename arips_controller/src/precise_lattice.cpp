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
    const double total = length.back();
    const auto a = planar(start), b = planar(goal);
    const auto first = planar(points.front()), last = planar(points.back());
    const auto adjusted = [&](double from, double to) {
        // The lattice collapses in-cell translations to a single pose.
        if (total < 1e-4) {return std::vector<Stamped>{start, goal};}
        auto result = points;
        for (size_t i = 0; i < result.size(); ++i) {
          const double t = std::clamp((length[i] - from) / (to - from), 0., 1.);
          result[i].pose.position.x += std::lerp(a.x - first.x, b.x - last.x, t);
          result[i].pose.position.y += std::lerp(a.y - first.y, b.y - last.y, t);
        }
        result.front().pose = start.pose;
        result.back().pose = goal.pose;
        return result;
      };

    // The search checked the path before this correction. In a tight spot the
    // even distribution may touch an obstacle. Then correct early or late.
    std::vector<std::pair<double, double>> spans{{0, total}};
    if (total > 2 * short_span) {
      spans.push_back({0, short_span});
      spans.push_back({total - short_span, total});
    }
    auto footprint = _costmap_ros->getRobotFootprint();
    std::lock_guard lock(*_costmap->getMutex());
    for (const auto & [from, to] : spans) {
      auto candidate = adjusted(from, to);
      if (isFree(candidate, a, footprint, canceled)) {
        points = std::move(candidate);
        return plan;
      }
    }
    throw nav2_core::NoValidPathCouldBeFound("Adjusted lattice path intersects obstacle");
  }

private:
  // Length for the whole correction, at most one cell diagonal.
  static constexpr double short_span = .4;

  bool isFree(
    const std::vector<Stamped> & points, Pose previous,
    const std::vector<geometry_msgs::msg::Point> & footprint,
    const std::function<bool()> & canceled)
  {
    FootprintCheck blocked(*_costmap, footprint, {});
    for (const auto & point : points) {
      if (canceled()) {
        throw nav2_core::PlannerCancelled("Planning canceled during endpoint validation");
      }
      const auto pose = planar(point);
      const auto travel = std::hypot(pose.x - previous.x, pose.y - previous.y) +
        0.35 * std::abs(angle(pose.yaw - previous.yaw));
      const int count = std::max(1, static_cast<int>(std::ceil(2 * travel / _costmap->getResolution())));
      for (int j = 1; j <= count; ++j) {
        if (blocked(interpolate(previous, pose, double(j) / count))) {return false;}
      }
      previous = pose;
    }
    return true;
  }
};
}  // namespace arips_controller

PLUGINLIB_EXPORT_CLASS(arips_controller::PreciseLattice, nav2_core::GlobalPlanner)
