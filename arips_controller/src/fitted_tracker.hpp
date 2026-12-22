#pragma once

#include "biarc.hpp"

namespace arips_controller
{
constexpr double arc_time = .1, wheel_acceleration = 2.;
inline double peak(Velocity v, double width)
{
  return std::abs(v.v) + std::abs(v.w) * width / 2;
}

namespace fit
{
struct Piece
{
  Pose start;
  Velocity velocity;
  size_t leg;
  double remaining;
};

inline double junction(Velocity a, Velocity b, double width)
{
  double change = 0;
  for (double offset : {-width / 2, width / 2}) {
    const double u = a.v + offset * a.w, v = b.v + offset * b.w;
    if (u * v < 0) {return 0;}
    change = std::max(change, std::abs(u - v));
  }
  // Reserve one 1 ms acceleration tick from the drive's 10 mm/s jump.
  return change ? .008 / change : 1.5;
}

// Use faster-wheel distance as the profile coordinate, including on pivots.
inline bool encode(
  const Curve & curve, Pose & pose, size_t leg, const Limits & limits,
  double width, std::vector<Piece> & pieces, bool final = true)
{
  const double acceleration = std::min(wheel_acceleration, limits.deceleration);
  struct Run {Velocity unit; double length, cap;};
  std::vector<Run> runs;
  std::vector<double> speed(curve.size() + 1);
  double travel = 0;
  for (auto p : curve) {
    travel += std::abs(p.travel);
  }
  for (auto p : curve) {
    const double length = peak({p.travel, p.turn}, width);
    Velocity unit{p.travel / length, p.turn / length};
    double cap = 1.5;
    if (unit.v) {
      const double crawl = final ? limits.goal_crawl_distance : limits.segment_end_crawl_distance;
      const double linear = travel <= crawl ? std::min(limits.min_speed,
            limits.speed) : limits.speed;
      cap = std::min(cap, linear / std::abs(unit.v));
    }
    if (unit.w) {cap = std::min(cap, limits.rotation / std::abs(unit.w));}
    if (unit.v && unit.w) {
      cap = std::min(cap, std::sqrt(limits.centrifugal / std::abs(unit.v * unit.w)));
    }
    if (!(cap > 0 && length > 0 && std::isfinite(length))) {return false;}
    if (!runs.empty()) {
      const auto & prev = runs.back();
      const double entry = speed[runs.size() - 1];
      speed[runs.size()] = std::min({prev.cap, cap, junction(prev.unit, unit, width),
            std::sqrt(entry * entry + 2 * acceleration * prev.length)});
    }
    runs.push_back({unit, length, cap});
  }
  for (size_t i = runs.size(); i-- > 0; ) {
    speed[i] = std::min(speed[i],
      std::sqrt(speed[i + 1] * speed[i + 1] + 2 * acceleration * runs[i].length));
  }
  for (size_t i = 0; i < runs.size(); ++i) {
    const auto [unit, length, cap] = runs[i];
    const double a = acceleration, u = speed[i], v = speed[i + 1];
    const double top = std::min(cap, std::sqrt(a * length + (u * u + v * v) / 2));
    const double up = (top - u) / a, down = (top - v) / a;
    const double total = (length + a * (up * up + down * down) / 2) / top;
    if (!(total < 3600)) {return false;}
    const int count = std::max(1, int(std::ceil(total / arc_time - 1e-10)));
    auto position = [&](double t) {
        if (t <= up) {return t * (u + a * t / 2);}
        if (t < total - down) {return top * t - a * up * up / 2;}
        return length - (total - t) * (v + a * (total - t) / 2);
      };
    const Pose start = pose;
    for (int j = 0; j < count; ++j) {
      const double ds = position(total * (j + 1) / count) - position(total * j / count);
      const Velocity cmd{float(unit.v * ds / arc_time), float(unit.w * ds / arc_time)};
      if (peak(cmd, width) < 1e-6) {return false;}
      pieces.push_back({pose, cmd, leg, travel});
      pose = predict(pose, cmd, arc_time);
      travel -= std::abs(cmd.v) * arc_time;
    }
    const auto exact = curve[i].at(start);
    if (distance(pose, exact) > 1e-6 || std::abs(angle(pose.yaw - exact.yaw)) > 1e-6) {
      return false;
    }
  }
  return true;
}

struct Leg {int direction; std::vector<Pose> points;};

inline std::vector<Leg> legs(const std::vector<Pose> & path)
{
  std::vector<Leg> result;
  if (path.empty()) {return result;}
  result.push_back({0, {path.front()}});
  for (size_t i = 1; i < path.size(); ++i) {
    const auto a = path[i - 1], b = path[i];
    if (distance(a, b) >= .0001) {
      const int dir = (b.x - a.x) * std::cos(a.yaw) + (b.y - a.y) * std::sin(a.yaw) < 0 ? -1 : 1;
      if (result.back().direction && result.back().direction != dir) {
        result.push_back({dir, {a}});
      }
      result.back().direction = dir;
    }
    result.back().points.push_back(b);
  }
  return result;
}

// Trim only consecutive edges. A distant branch can cross the current one.
inline std::vector<Pose> suffix(const std::vector<Pose> & points, Pose pose)
{
  size_t edge = 0;
  Pose best = points.front();
  for (size_t i = 1; i < points.size(); ++i) {
    auto a = points[i - 1], b = points[i];
    const double x = b.x - a.x, y = b.y - a.y;
    if (x * x + y * y < 1e-8) {continue;}
    const double t = std::clamp(((pose.x - a.x) * x + (pose.y - a.y) * y) / (x * x + y * y), 0.,
          1.);
    const auto p = interpolate(a, b, t);
    if (distance(p, pose) > distance(best, pose) + 1e-9) {break;}
    best = p;
    edge = i - 1;
    if (t < 1) {break;}
  }
  std::vector<Pose> path(points.begin() + edge, points.end());
  path.front() = best;
  return path;
}
}  // namespace fit

class FittedTracker
{
  std::shared_ptr<const std::vector<fit::Leg>> legs_;
  std::shared_ptr<const std::vector<fit::Piece>> plan_;
  size_t next_ = 0;
  size_t leg_ = 0;
  Pose end_{};

public:
  FittedTracker() = default;
  explicit FittedTracker(const std::vector<Pose> & path)
  : legs_(std::make_shared<const std::vector<fit::Leg>>(fit::legs(path))) {}

  bool done() const {return plan_ && next_ == plan_->size();}
  double remaining() const {return plan_ && !done() ? plan_->at(next_).remaining : 0;}
  void invalidate() {plan_.reset(); next_ = 0;}

  bool prepare(Pose pose, const Limits & limits, double width, const fit::Blocked & check)
  {
    if (plan_) {
      const auto expected = done() ? end_ : plan_->at(next_).start;
      if (fit::distance(expected, pose) < std::min(.0015, limits.xy) &&
        std::abs(angle(expected.yaw - pose.yaw)) < std::min(.003, limits.yaw)) {return true;}
    }
    if (!legs_ || legs_->empty()) {return false;}
    auto plan = std::make_shared<std::vector<fit::Piece>>();
    // Distant geometry is provisional outside the rolling local costmap.
    // Always check the full execution horizon again before enqueueing.
    auto blocked = [&](Pose p) {return fit::distance(p, pose) < 1. && check(p);};
    Pose start = pose;
    for (size_t i = leg_; i < legs_->size(); ++i) {
      const auto & leg = legs_->at(i);
      auto path = i == leg_ ? fit::suffix(leg.points, start) : leg.points;
      if (path.size() == 1) {path.push_back(path.front());}
      int direction = leg.direction;
      if (!direction && fit::distance(start, path.back()) > limits.xy) {
        const auto goal = path.back();
        direction = (goal.x - start.x) * std::cos(start.yaw) +
          (goal.y - start.y) * std::sin(start.yaw) < 0 ? -1 : 1;
      }
      auto curve = fit::Fitter(path, direction, width, blocked).fit(start);
      if (!curve || !fit::encode(*curve, start, i, limits, width, *plan, i + 1 == legs_->size())) {
        return false;
      }
    }
    end_ = start;
    plan_ = plan;
    next_ = 0;
    return true;
  }

  bool safe(Pose pose, double horizon, const fit::Blocked & check) const
  {
    if (check(pose)) {return false;}
    for (size_t i = next_; i < plan_->size() && horizon > 1e-8; ++i, horizon -= arc_time) {
      auto v = plan_->at(i).velocity;
      for (int j = 0; j < 10; ++j) {
        pose = predict(pose, v, arc_time / 10);
        if (check(pose)) {return false;}
      }
    }
    return true;
  }

  template<class Append>
  void trace(Append append) const
  {
    for (const auto & leg : *legs_) {
      for (auto p : leg.points) {append(p, true);}
    }
    for (const auto & piece : *plan_) {append(piece.start, false);}
    append(end_, false);
  }

  Velocity take()
  {
    if (done()) {return {};}
    const auto & p = plan_->at(next_++);
    leg_ = p.leg;
    return p.velocity;
  }
};
}  // namespace arips_controller
