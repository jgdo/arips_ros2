#pragma once

#include "motion.hpp"

#include <string>

namespace arips_controller
{
struct Point {double x, y;};

// Straight front edge of an obstacle. yaw is the heading of a robot facing it.
struct Edge
{
  Point point;
  double yaw;

  // How far a point is in front of the edge. Negative behind it.
  double distance(Point p) const
  {
    return (point.x - p.x) * std::cos(yaw) + (point.y - p.y) * std::sin(yaw);
  }
};

// Points of one measurement in a frame without jumps.
struct EdgeScan
{
  std::vector<Point> points;
  // A horizontal surface is seen from above. Its nearest points are the edge. The
  // lidar sees the front itself, where the nearest points are only noise.
  bool surface = false;
};

struct EdgeParams
{
  double front = .094;           // Wheel center to robot front.
  double half_width = .21;       // The robot looks for an edge as wide as itself.
  double window = .30;           // Search this far before and behind the front at the goal.
  double strip = .02;
  double tolerance = .015;       // Largest distance of a strip to the line.
  double min_length = .12;
  // The Kinect cloud holds the mean of the points in each 3 cm voxel. The first one
  // lies 0 to 1.5 cm behind the edge.
  double surface_offset = .0075;
};

namespace dock
{
inline double median(std::vector<double> values)
{
  const auto middle = values.begin() + values.size() / 2;
  std::nth_element(values.begin(), middle, values.end());
  return *middle;
}

// Front of the obstacle in each strip, as (x, y) in the frame of the goal.
inline std::vector<Point> front(
  const std::vector<EdgeScan> & scans, Pose goal, const EdgeParams & params, bool surface)
{
  const size_t count = std::ceil(2 * params.half_width / params.strip);
  std::vector<std::vector<double>> strips(count);
  const double c = std::cos(goal.yaw), s = std::sin(goal.yaw);
  for (const auto & scan : scans) {
    if (scan.surface != surface) {continue;}
    std::vector<double> nearest(count, INFINITY);
    for (const auto & p : scan.points) {
      const double dx = p.x - goal.x, dy = p.y - goal.y;
      const double x = c * dx + s * dy, y = c * dy - s * dx;
      const double i = std::floor((y + params.half_width) / params.strip);
      if (std::abs(x - params.front) > params.window || i < 0 || i >= count) {continue;}
      if (surface) {
        nearest[i] = std::min(nearest[i], x - params.surface_offset);
      } else {
        strips[i].push_back(x);
      }
    }
    for (size_t i = 0; i < count; ++i) {
      if (std::isfinite(nearest[i])) {strips[i].push_back(nearest[i]);}
    }
  }
  std::vector<Point> result;
  for (size_t i = 0; i < count; ++i) {
    auto & strip = strips[i];
    std::sort(strip.begin(), strip.end());
    // A single point in front of the others is an outlier.
    if (!surface) {
      while (strip.size() > 1 && strip[1] - strip[0] > .03) {strip.erase(strip.begin());}
      const auto end = std::find_if(strip.begin(), strip.end(),
          [&](double x) {return x > strip.front() + .06;});
      strip.erase(end, strip.end());
    }
    if (strip.size() < 2) {continue;}
    result.push_back({median(strip), (i + .5) * params.strip - params.half_width});
  }
  return result;
}

struct Line {double x, slope;};  // x + slope * y

// Line through most strips, with at most two of them in front of it.
inline std::optional<Line> fitLine(const std::vector<Point> & points, const EdgeParams & params)
{
  std::vector<Point> best;
  double best_error = INFINITY;
  for (size_t i = 0; i < points.size(); ++i) {
    for (size_t j = i + 1; j < points.size(); ++j) {
      const double slope = (points[j].x - points[i].x) / (points[j].y - points[i].y);
      // Beyond 45 degrees it is the side of the obstacle.
      if (points[j].y - points[i].y < params.min_length / 2 || std::abs(slope) > 1) {continue;}
      std::vector<Point> inliers;
      int before = 0;
      double error = 0;
      for (const auto & p : points) {
        const double d = p.x - points[i].x - slope * (p.y - points[i].y);
        const double off = d / std::hypot(1, slope);
        if (off < -params.tolerance) {++before;}
        if (std::abs(off) > params.tolerance) {continue;}
        inliers.push_back(p);
        error += off * off;
      }
      if (before > 2 || inliers.size() < best.size() ||
        (inliers.size() == best.size() && error >= best_error)) {continue;}
      best = std::move(inliers);
      best_error = error;
    }
  }
  if (best.size() < 2 || best.back().y - best.front().y < params.min_length ||
    best.size() * params.strip < .6 * (best.back().y - best.front().y)) {return std::nullopt;}
  double mx = 0, my = 0, xy = 0, yy = 0;
  for (const auto & p : best) {
    mx += p.x / best.size();
    my += p.y / best.size();
  }
  for (const auto & p : best) {
    xy += (p.x - mx) * (p.y - my);
    yy += (p.y - my) * (p.y - my);
  }
  return Line{mx - xy / yy * my, xy / yy};
}
}  // namespace dock

// Edge in front of a robot at the goal pose. Scans and goal are in the same frame.
inline std::optional<Edge> findEdge(
  const std::vector<EdgeScan> & scans, Pose goal, const EdgeParams & params)
{
  std::optional<dock::Line> nearest;
  // A tabletop hangs over the legs that the lidar sees. Take what comes first.
  for (const bool surface : {false, true}) {
    const auto line = dock::fitLine(dock::front(scans, goal, params, surface), params);
    if (line && (!nearest || line->x < nearest->x)) {nearest = line;}
  }
  if (!nearest) {return std::nullopt;}
  return Edge{{goal.x + std::cos(goal.yaw) * nearest->x, goal.y + std::sin(goal.yaw) * nearest->x},
    angle(goal.yaw - std::atan(nearest->slope))};
}

// Pose facing the edge at this distance, at the same place along it as the goal.
inline Pose dockPose(const Edge & edge, Pose goal, double front, double gap)
{
  const double travel = edge.distance({goal.x, goal.y}) - front - gap;
  return {goal.x + travel * std::cos(edge.yaw), goal.y + travel * std::sin(edge.yaw), edge.yaw};
}

struct DockParams
{
  double speed = .08, final_speed = .03, rotation = .4;
  double acceleration = .3, rot_acceleration = 1.;
  double slowdown_distance = .10;
  // Closer than this the sensors lose the edge. Go on with the stored one.
  double snapshot_distance = .05;
  double look_time = .5, look_timeout = 3., lost_time = .2;
  double yaw_tolerance = .009;
  double max_edge_step = .03;
  double blocked_timeout = 3.;
  double stuck_time = 1., stuck_gap = .02;
};

// Turns to face an edge and drives straight against it. All poses are in odom.
class DockTracker
{
public:
  enum class Phase {Look, Turn, Drive, Final, Stop, Done, Failed};
  enum class Error {None, NoEdge, Blocked, Stuck};

private:
  DockParams params_;
  std::vector<Point> outline_;  // Robot outline around the wheel center.
  double gap_;
  Phase phase_ = Phase::Look;
  Error error_ = Error::None;
  std::string reason_;
  std::optional<Edge> edge_;
  Velocity last_{};
  double look_ = 0, looked_ = 0, unseen_ = 0, blocked_ = 0, final_time_ = 0, final_limit_ = 0;
  double turned_ = 0;
  int turns_ = 0;

public:
  DockTracker(const DockParams & params, std::vector<Point> outline, double gap)
  : params_(params), outline_(std::move(outline)), gap_(gap) {}

  Phase phase() const {return phase_;}
  Error error() const {return error_;}
  const std::string & reason() const {return reason_;}
  const std::optional<Edge> & edge() const {return edge_;}
  Velocity last() const {return last_;}
  // From here on, new measurements no longer count.
  bool frozen() const {return phase_ == Phase::Final || phase_ == Phase::Stop ||
           phase_ == Phase::Done;}

  // Distance between the robot and the edge.
  double distance(Pose pose) const
  {
    double nearest = INFINITY;
    const double c = std::cos(pose.yaw), s = std::sin(pose.yaw);
    for (const auto & p : outline_) {
      nearest = std::min(nearest, edge_->distance(
          {pose.x + c * p.x - s * p.y, pose.y + s * p.x + c * p.y}));
    }
    return nearest;
  }

  Velocity stop()
  {
    return last_ = {0, 0};
  }

  // pose: where this command takes effect. rest: the wheels have stopped.
  // seen: the edge in the newest measurements.
  Velocity step(Pose pose, bool rest, double dt, const std::optional<Edge> & seen, bool blocked)
  {
    if (phase_ == Phase::Done || phase_ == Phase::Failed) {return stop();}
    if (blocked && phase_ != Phase::Look && phase_ != Phase::Stop) {
      blocked_ += dt;
      if (blocked_ > params_.blocked_timeout) {fail(Error::Blocked, "obstacle before the edge");}
      return stop();
    }
    blocked_ = 0;
    if (phase_ == Phase::Look) {return look(pose, rest, dt, seen);}
    if (phase_ == Phase::Turn) {return turn(pose, rest, dt);}
    if (phase_ == Phase::Stop) {
      if (rest) {finish(pose);}
      return stop();
    }
    if (phase_ == Phase::Drive) {
      // Reject a jump. The edge does not move, so something else was measured.
      if (seen && std::abs(moved(*seen, pose)) < params_.max_edge_step) {
        edge_ = seen;
        unseen_ = 0;
      } else if ((unseen_ += dt) > params_.lost_time) {
        fail(Error::NoEdge, "lost sight of the edge");
        return stop();
      }
      if (distance(pose) <= params_.snapshot_distance) {
        phase_ = Phase::Final;
        final_limit_ = std::max(0., distance(pose) - gap_) / params_.final_speed +
          params_.stuck_time;
      }
    }
    const double left = distance(pose) - gap_;
    const double slow = std::clamp((left + gap_ - params_.snapshot_distance) /
        params_.slowdown_distance, 0., 1.);
    double v = std::lerp(params_.final_speed, params_.speed, slow);
    v = std::min(v, last_.v + params_.acceleration * dt);
    if (phase_ == Phase::Final) {final_time_ += dt;}
    // A blocked robot must not push for long.
    if (left <= v * dt / 2 || (phase_ == Phase::Final && final_time_ > final_limit_)) {
      phase_ = Phase::Stop;
      return stop();
    }
    const double w = std::clamp(2 * angle(edge_->yaw - pose.yaw), -.2, .2);
    return last_ = {v, w};
  }

private:
  double moved(const Edge & seen, Pose pose) const
  {
    return seen.distance({pose.x, pose.y}) - edge_->distance({pose.x, pose.y});
  }

  void fail(Error error, const std::string & reason)
  {
    phase_ = Phase::Failed;
    error_ = error;
    reason_ = reason;
  }

  Velocity look(Pose pose, bool rest, double dt, const std::optional<Edge> & seen)
  {
    if (!rest) {return stop();}
    look_ += dt;
    looked_ += dt;
    // Only measurements taken at rest count.
    if (looked_ >= params_.look_time && seen) {
      edge_ = seen;
      look_ = looked_ = unseen_ = 0;
      const bool facing = std::abs(angle(edge_->yaw - pose.yaw)) < params_.yaw_tolerance;
      phase_ = facing || turns_ >= 3 ? Phase::Drive : Phase::Turn;
      turned_ = 0;
      ++turns_;
    } else if (look_ > params_.look_timeout) {
      fail(Error::NoEdge, "no clear edge in front of the robot");
    }
    return stop();
  }

  Velocity turn(Pose pose, bool rest, double dt)
  {
    const double left = angle(edge_->yaw - pose.yaw);
    turned_ += dt;
    if (std::abs(left) < params_.yaw_tolerance / 2 || turned_ > 10) {
      // Measure again from the new heading.
      if (rest) {phase_ = Phase::Look;}
      return stop();
    }
    const double w = std::min({params_.rotation, std::abs(left) / dt,
          std::sqrt(params_.rot_acceleration * std::abs(left)),
          std::abs(last_.w) + params_.rot_acceleration * dt});
    return last_ = {0, std::copysign(w, left)};
  }

  void finish(Pose pose)
  {
    phase_ = Phase::Done;
    if (distance(pose) - gap_ > params_.stuck_gap) {
      fail(Error::Stuck, "stopped too far from the edge");
    }
  }
};
}  // namespace arips_controller
