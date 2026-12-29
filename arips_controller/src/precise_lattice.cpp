#include "collision.hpp"
#include "free_goal.hpp"
#include <algorithm>
#include <chrono>
#include <nav2_smac_planner/smac_planner_lattice.hpp>
#include <pluginlib/class_list_macros.hpp>

namespace arips_controller
{
class PreciseLattice : public nav2_smac_planner::SmacPlannerLattice
{
  using Stamped = geometry_msgs::msg::PoseStamped;

  struct AdjustedPathBlocked : nav2_core::NoValidPathCouldBeFound
  {
    using NoValidPathCouldBeFound::NoValidPathCouldBeFound;
  };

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

  // Ends at the exact goal. Only if that is occupied or wedged in, end at a
  // free pose nearby with the same heading.
  nav_msgs::msg::Path createPlan(
    const Stamped & measured, const Stamped & goal, const std::vector<Stamped> & via,
    std::function<bool()> canceled) override
  {
    const auto start = freeStart(measured);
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
      if (occupied) {
        nearby = freeGoals(wanted, goal_reach_, blocked);
      } else if (!approachable(wanted, blocked)) {
        // The lattice moves sideways in steps of one cell. A narrow passage
        // beside the goal rarely leaves room for that, and a search without a
        // result takes seconds. Aim for the middle of the passage instead.
        nearby = freeGoals(wanted, goal_reach_, blocked);
        const auto middle = std::find_if(nearby.begin(), nearby.end(), [&](Pose p) {
            return approachable(p, blocked, .01);
          });
        if (middle == nearby.end()) {nearby.clear();} else {nearby = {*middle};}
      }
    }
    if (!occupied && nearby.empty()) {return planTo(start, goal, via, canceled);}
    if (!occupied) {
      // The exact goal matters, for example at a door handle. Shift it only if
      // the search does not find a way there soon.
      const auto expired = [&] {return Clock::now() - begin > exact_goal_time;};
      try {
        return planTo(start, goal, via, [&] {return canceled() || expired();});
      } catch (const nav2_core::PlannerCancelled &) {
        if (canceled()) {throw;}
      } catch (const nav2_core::NoValidPathCouldBeFound &) {
      } catch (const nav2_core::GoalOccupied &) {
      }
    }

    const auto shifting = Clock::now();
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
        RCLCPP_WARN(_logger, "Goal is %s, planning to a free pose %.0f mm away",
          occupied ? "occupied" : "hard to reach", 1000 * std::hypot(pose.x - wanted.x, pose.y - wanted.y));
        return plan;
      } catch (const nav2_core::GoalOccupied &) {
        // The search rounds the goal to its grid. Rejected at once, try the next.
      } catch (const nav2_core::NoValidPathCouldBeFound &) {
        failed.push_back(pose);
      }
      // A search without a result can take long.
      if (failed.size() >= 3 || Clock::now() - shifting > std::chrono::seconds(2)) {break;}
    }
    if (!occupied) {return planTo(start, goal, via, canceled);}
    throw nav2_core::GoalOccupied(nearby.empty() ?
      "Goal is occupied and no pose nearby is free" :
      "Goal is occupied and no free pose nearby can be reached");
  }

private:
  // After a localization jump, the robot may seem to stand in a wall. Then
  // begin at the nearest free pose. The controller steers to the path. The
  // search rounds the heading, so in a narrow passage the pose must be free
  // with the rounded one, too.
  Stamped freeStart(Stamped start)
  {
    const Pose measured = planar(start);
    const auto footprint = _costmap_ros->getRobotFootprint();
    std::lock_guard lock(*_costmap->getMutex());
    FootprintCheck occupied(*_costmap, footprint, {});
    const double heading = *std::ranges::min_element(_metadata.heading_angles, {}, [&](double a) {
        return std::abs(angle(a - measured.yaw));
      });
    const auto blocked = [&](Pose p) {return occupied(p) || occupied(Pose{p.x, p.y, heading});};
    if (!blocked(measured)) {return start;}
    const auto nearby = freeGoals(measured, start_reach, blocked);
    if (nearby.empty()) {return start;}
    start.pose.position.x = nearby.front().x;
    start.pose.position.y = nearby.front().y;
    RCLCPP_WARN(_logger, "Start is occupied, planning from a free pose %.0f mm away",
      1000 * std::hypot(nearby.front().x - measured.x, nearby.front().y - measured.y));
    return start;
  }

  // For a goal in a narrow passage, before it is shifted.
  static constexpr std::chrono::seconds exact_goal_time{2};

  // Largest expected localization error.
  static constexpr double start_reach = .05;

  nav_msgs::msg::Path planTo(
    const Stamped & start, const Stamped & goal, const std::vector<Stamped> & via,
    std::function<bool()> canceled)
  {
    // All poses of a search have the offset of its start within their cells, so
    // it ends up to half a cell beside the goal per axis. Close to an obstacle
    // that pose may be occupied although the goal is free. Then search with
    // the offset of the goal and correct the start instead.
    const double cell = _costmap->getResolution();
    auto aligned = start;
    auto & from = aligned.pose.position;
    from.x += std::remainder(goal.pose.position.x - from.x, cell);
    from.y += std::remainder(goal.pose.position.y - from.y, cell);
    bool goal_first;
    {
      const auto footprint = _costmap_ros->getRobotFootprint();
      std::lock_guard lock(*_costmap->getMutex());
      FootprintCheck blocked(*_costmap, footprint, {});
      Pose end = planar(goal);
      const bool reachable = approachable(end, blocked);
      end.x += start.pose.position.x - from.x;
      end.y += start.pose.position.y - from.y;
      // Known to fail, so do not spend seconds on it first.
      goal_first = reachable && !approachable(end, blocked) && !blocked(planar(aligned));
    }
    std::vector<Stamped> origins{start, aligned};
    if (goal_first) {std::swap(origins[0], origins[1]);}
    std::exception_ptr failure;
    for (size_t i = 0; i < origins.size(); ++i) {
      try {
        return planFrom(start, origins[i], goal, via, canceled);
      } catch (const AdjustedPathBlocked &) {
        // The search and the final check sample a turn at different poses, which
        // matters within millimetres of an obstacle. Try other offsets, too.
        if (!failure) {failure = std::current_exception();}
        if (origins.size() == 2) {
          for (auto [x, y] : {std::pair{0., .5}, {.5, 0.}, {.5, .5}}) {
            auto shifted = start;
            shifted.pose.position.x += x * cell;
            shifted.pose.position.y += y * cell;
            origins.push_back(shifted);
          }
        }
      } catch (const nav2_core::NoValidPathCouldBeFound &) {
        if (!failure) {failure = std::current_exception();}
      } catch (const nav2_core::StartOccupied &) {
        // For the others, only the shifted start is. Report the first failure.
        if (!failure && !i) {failure = std::current_exception();}
      }
    }
    std::rethrow_exception(failure);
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
    throw AdjustedPathBlocked("Adjusted lattice path intersects obstacle");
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
