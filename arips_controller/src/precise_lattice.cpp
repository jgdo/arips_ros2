#include "collision.hpp"
#include "free_goal.hpp"
#include <chrono>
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

  double goal_reach_ = .1;

public:
  void configure(
    const nav2::LifecycleNode::WeakPtr & parent, std::string name,
    nav2::TransformBuffer::SharedPtr tf,
    std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap) override
  {
    nav2_smac_planner::SmacPlannerLattice::configure(parent, name, tf, costmap);
    goal_reach_ = parent.lock()->declare_or_get_parameter(
      name + ".nearest_free_goal_distance", goal_reach_);
  }

  // Ends at the exact goal. Only if that is occupied, end at a free pose
  // nearby with the same heading.
  nav_msgs::msg::Path createPlan(
    const Stamped & start, const Stamped & goal, const std::vector<Stamped> & via,
    std::function<bool()> canceled) override
  {
    using Clock = std::chrono::steady_clock;
    const auto begin = Clock::now();
    const Pose wanted = planar(goal);
    std::vector<Pose> nearby;
    bool occupied;
    {
      const auto footprint = _costmap_ros->getRobotFootprint();
      std::lock_guard lock(*_costmap->getMutex());
      FootprintCheck blocked(*_costmap, footprint, {});
      occupied = blocked(wanted);
      if (occupied) {nearby = freeGoals(wanted, goal_reach_, blocked);}
    }
    if (!occupied) {return planTo(start, goal, via, canceled);}

    std::vector<Pose> failed;  // Searched without a result.
    for (const auto & pose : nearby) {
      // Neighbors of a failed pose most likely fail for the same reason.
      if (std::any_of(failed.begin(), failed.end(), [&](Pose f) {
          return std::hypot(f.x - pose.x, f.y - pose.y) < .03;
        })) {continue;}
      auto target = goal;
      target.pose.position.x = pose.x;
      target.pose.position.y = pose.y;
      try {
        auto plan = planTo(start, target, via, canceled);
        RCLCPP_WARN(_logger, "Goal is occupied, planning to a free pose %.0f mm away",
          1000 * std::hypot(pose.x - wanted.x, pose.y - wanted.y));
        return plan;
      } catch (const nav2_core::GoalOccupied &) {
        // The search rounds the goal to its grid. Rejected at once, try the next.
      } catch (const nav2_core::NoValidPathCouldBeFound &) {
        failed.push_back(pose);
      }
      // A search without a result can take long.
      if (failed.size() >= 3 || Clock::now() - begin > std::chrono::seconds(2)) {break;}
    }
    throw nav2_core::GoalOccupied(nearby.empty() ?
      "Goal is occupied and no pose nearby is free" :
      "Goal is occupied and no free pose nearby can be reached");
  }

private:
  nav_msgs::msg::Path planTo(
    const Stamped & start, const Stamped & goal, const std::vector<Stamped> & via,
    std::function<bool()> canceled)
  {
    try {
      return planFrom(start, start, goal, via, canceled);
    } catch (const nav2_core::NoValidPathCouldBeFound &) {
      // All poses of a search have the offset of its start within their cells, so
      // it ends up to half a cell beside the goal per axis. Close to an obstacle
      // that pose may be occupied although the goal is free. Search again with
      // the offset of the goal and correct the start instead.
      const double cell = _costmap->getResolution();
      auto aligned = start;
      auto & from = aligned.pose.position;
      from.x += std::remainder(goal.pose.position.x - from.x, cell);
      from.y += std::remainder(goal.pose.position.y - from.y, cell);
      try {
        return planFrom(start, aligned, goal, via, canceled);
      } catch (const nav2_core::StartOccupied &) {
        // Only the shifted start is. Report the first failure.
      }
      throw;
    }
  }

  // Plans from start to goal. The lattice search begins at search_start, at
  // most half a cell away per axis.
  nav_msgs::msg::Path planFrom(
    const Stamped & start, const Stamped & search_start, const Stamped & goal,
    const std::vector<Stamped> & via, std::function<bool()> canceled)
  {
    auto plan = nav2_smac_planner::SmacPlannerLattice::createPlan(
      search_start, goal, via, canceled);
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
