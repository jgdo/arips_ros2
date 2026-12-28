#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <optional>
#include <vector>

namespace arips_controller
{
struct Pose {double x, y, yaw;};
struct Velocity
{
  double v, w;
  const char * limiter = "stopped";
};
struct Limits
{
  double speed = 0.1, rotation = 0.8, centrifugal = 0.2;
  double lookahead = 0.3, xy = 0.015, yaw = 0.05;
  double deceleration = 0.5, min_speed = 0.05;
  double goal_crawl_distance = 0.03, segment_end_crawl_distance = 0.03;
  double max_deviation = .15, goal_xy = .080;
  double slowdown_distance = .35, approach_speed = .05, approach_rotation = .30;
  double refit_xy = .060, refit_yaw = .080;
  double orientation_entry = .030, goal_yaw = std::numbers::pi / 60;
  const char * speed_source = "max_vel";
};

inline double angle(double a)
{
  return std::remainder(a, 2 * std::numbers::pi);
}

inline Pose interpolate(Pose a, Pose b, double t)
{
  return {a.x + t * (b.x - a.x), a.y + t * (b.y - a.y),
    angle(a.yaw + t * angle(b.yaw - a.yaw))};
}

inline Pose predict(Pose pose, Velocity velocity, double dt)
{
  const double half = velocity.w * dt / 2;
  const double chord = velocity.v * dt * (half == 0 ? 1 : std::sin(half) / half);
  return {pose.x + chord * std::cos(pose.yaw + half),
    pose.y + chord * std::sin(pose.yaw + half), pose.yaw + 2 * half};
}

inline Velocity pursuit(double curvature, int direction, const Limits & limits)
{
  const double k = std::abs(curvature);
  double speed = limits.speed;
  const char * limiter = limits.speed_source;
  if (k > 0) {
    const double rotation_cap = limits.rotation / k;
    const double acceleration_cap = std::sqrt(limits.centrifugal / k);
    if (rotation_cap < speed) {
      speed = rotation_cap;
      limiter = "max_rot_vel";
    }
    if (acceleration_cap < speed) {
      speed = acceleration_cap;
      limiter = "max_centrifugal_accel";
    }
  }
  return {direction * speed, direction * speed * curvature, limiter};
}

inline double stoppingDistance(double speed, const Limits & limits)
{
  return speed * speed / (2 * limits.deceleration);
}

inline Velocity brake(Velocity cmd, double remaining, bool final, const Limits & limits)
{
  const double crawl = final ? limits.goal_crawl_distance : limits.segment_end_crawl_distance;
  // Anchor the ramp to the maximum speed, independent of the current turn or odometry.
  const double ramp = stoppingDistance(limits.speed, limits);
  if (remaining >= crawl + ramp || std::abs(cmd.v) <= limits.min_speed) {
    return cmd;
  }
  const double fraction = std::max(0.0, remaining - crawl) / ramp;
  const double cap = std::lerp(limits.min_speed, limits.speed, fraction);
  if (cap >= std::abs(cmd.v)) {
    return cmd;
  }
  const char * limiter = remaining > crawl ? "segment_braking" :
    (final ? "goal_crawl" : "segment_end_crawl");
  return {std::copysign(cap, cmd.v), cmd.w * (cap / std::abs(cmd.v)), limiter};
}

struct Segment
{
  int direction;  // +1 forward, -1 reverse, 0 pivot
  std::vector<Pose> points;
  std::vector<double> remaining;  // Polyline length from each vertex to this segment's end.
};

inline std::vector<Segment> split(const std::vector<Pose> & path)
{
  std::vector<Segment> segments;
  for (size_t i = 1; i < path.size(); ++i) {
    const auto a = path[i - 1], b = path[i];
    const double dx = b.x - a.x, dy = b.y - a.y;
    int direction = 0;
    if (std::hypot(dx, dy) >= 1e-4) {
      direction = dx * std::cos(a.yaw) + dy * std::sin(a.yaw) >= 0 ? 1 : -1;
    } else if (std::abs(angle(b.yaw - a.yaw)) < 1e-6) {
      continue;
    }
    if (segments.empty() || segments.back().direction != direction) {
      segments.push_back({direction, {a}, {}});
    }
    segments.back().points.push_back(b);
  }
  for (auto & segment : segments) {
    const auto & points = segment.points;
    segment.remaining.resize(points.size());
    for (size_t i = points.size() - 1; i > 0; --i) {
      segment.remaining[i - 1] = segment.remaining[i] +
        std::hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y);
    }
  }
  return segments;
}

class Tracker
{
  // Copies used by the rollout share the path but have independent cursors.
  std::shared_ptr<const std::vector<Segment>> segments_;
  size_t active_ = 0, edge_ = 0;
  bool aligning_ = false;
  double remaining_ = 0;

  // Project only onto consecutive edges. A later branch may cross this one.
  Pose carrot(const Segment & segment, Pose robot, double distance)
  {
    const auto & path = segment.points;
    auto project = [&](size_t i) {
        const auto a = path[i], b = path[i + 1];
        const double dx = b.x - a.x, dy = b.y - a.y;
        const double t = std::clamp(((robot.x - a.x) * dx + (robot.y - a.y) * dy) /
          (dx * dx + dy * dy), 0.0, 1.0);
        return interpolate(a, b, t);
      };
    auto error = [&](Pose p) {return std::hypot(p.x - robot.x, p.y - robot.y);};
    Pose start = project(edge_);
    while (edge_ + 2 < path.size()) {
      auto next = project(edge_ + 1);
      if (error(next) >= error(start) && error(start) < error(path[edge_ + 1])) {
        break;
      }
      ++edge_;
      start = next;
    }
    const auto & next = path[edge_ + 1];
    remaining_ = std::hypot(next.x - start.x, next.y - start.y) + segment.remaining[edge_ + 1];
    for (size_t i = edge_ + 1; i < path.size(); ++i) {
      const auto end = path[i];
      const double dx = end.x - start.x, dy = end.y - start.y;
      const double length = std::hypot(dx, dy);
      if (length > distance) {
        return interpolate(start, end, distance / length);
      }
      distance -= length;
      start = end;
    }
    return path.back();
  }

public:
  explicit Tracker(const std::vector<Pose> & path = {}) : segments_(
      std::make_shared<const std::vector<Segment>>(split(path))) {}

  bool done() const {return active_ >= segments_->size();}
  double remaining() const {return remaining_;}

  Velocity step(Pose robot, const Limits & limits, Pose * lookahead = nullptr)
  {
    remaining_ = 0;
    if (lookahead) {
      *lookahead = segments_->empty() ? robot : segments_->back().points.back();
    }
    if (active_ >= segments_->size()) {
      return {0, 0, "path_complete"};
    }
    if (limits.speed <= 0) {
      return {0, 0, limits.speed_source};
    }
    const auto & segment = (*segments_)[active_];
    const auto & path = segment.points;
    const auto goal = path.back();
    const double distance = std::hypot(goal.x - robot.x, goal.y - robot.y);
    Pose target{};
    if (segment.direction != 0 && !aligning_) {
      target = carrot(segment, robot, limits.lookahead);
      aligning_ = edge_ + 2 == path.size() && distance <= limits.xy;
    }
    if (lookahead) {
      *lookahead = segment.direction == 0 || aligning_ ? goal : target;
    }
    if (segment.direction == 0 || aligning_) {
      const double delta = angle(goal.yaw - robot.yaw);
      if (std::abs(delta) > limits.yaw) {
        return {0, std::clamp(3 * delta, -limits.rotation, limits.rotation),
          aligning_ ? "endpoint_alignment" : "rotate_in_place"};
      }
      ++active_;
      edge_ = 0;
      aligning_ = false;
      return {0, 0, "segment_end"};
    }
    const double dx = target.x - robot.x, dy = target.y - robot.y;
    const double lateral = dy * std::cos(robot.yaw) - dx * std::sin(robot.yaw);
    const double squared = dx * dx + dy * dy;
    if (squared < 1e-12) {
      return {};
    }
    const auto cmd = pursuit(2 * lateral / squared, segment.direction, limits);
    return brake(cmd, remaining_, active_ + 1 == segments_->size(), limits);
  }
};

struct RolloutResult
{
  std::optional<Velocity> velocity;
  std::vector<Pose> targets;
  std::vector<Pose> trajectory;
  bool proximity = false, close_lookahead_active = false;
  double lookahead = 0, segment_remaining = 0, stopping_distance = 0;
};

struct Rollout
{
  double horizon = 1.5;
  double period = 0.05;
  int64_t halvings = 2;

  double close_lookahead = 0.1;

  template<class Collision, class Near = bool (*)(Pose)>
  RolloutResult select(
    Tracker & tracker, Pose start, Limits limits, Collision collides,
    Near near_obstacle = [](Pose) {return false;},
    std::vector<Velocity> * preview = nullptr) const
  {
    RolloutResult result;
    result.trajectory.push_back(start);
    result.proximity = near_obstacle(start);
    if (collides(start)) {
      return result;
    }
    if (result.proximity && limits.lookahead > close_lookahead) {
      result.close_lookahead_active = true;
      limits.lookahead = close_lookahead;
    }
    int64_t retries = 0;
    while (true) {
      result.lookahead = limits.lookahead;
      Tracker first = tracker;
      // Record only the current target of each trial, never its future samples.
      Pose target;
      const auto initial = first.step(start, limits, &target);
      result.segment_remaining = first.remaining();
      result.targets.push_back(target);
      // Keep just the final trial so RViz never joins separate trajectories.
      result.trajectory.resize(1);
      if (preview) {preview->clear();}
      Tracker simulation = first;
      Pose pose = start;
      Velocity velocity = initial;
      for (double remaining = horizon; ; remaining -= period) {
        pose = predict(pose, velocity, std::min(period, remaining));
        // Restart from the original tracker. A proximity probe is not a collision retry.
        result.proximity = result.proximity || near_obstacle(pose);
        if (limits.lookahead > close_lookahead && result.proximity) {
          result.close_lookahead_active = true;
          limits.lookahead = close_lookahead;
          result.targets.pop_back();
          break;
        }
        result.trajectory.push_back(pose);
        if (preview) {preview->push_back(velocity);}
        if (collides(pose)) {
          if (retries >= halvings) {
            return result;
          }
          ++retries;
          limits.lookahead *= 0.5;
          break;
        }
        if (remaining <= period + 1e-12) {
          result.velocity = initial;
          tracker = first;
          return result;
        }
        velocity = simulation.step(pose, limits);
      }
    }
  }
};
}  // namespace arips_controller
