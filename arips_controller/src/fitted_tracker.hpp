#pragma once

#include "smooth_curve.hpp"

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
  double width, std::vector<Piece> & pieces, bool final = true, Velocity incoming = {})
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
    if (runs.empty() && peak(incoming, width) > 0) {
      const double u = peak(incoming, width);
      speed.front() = std::min({cap, u,
        junction({incoming.v / u, incoming.w / u}, unit, width)});
    }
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

// Plan in distance first, then integrate the resulting motion over whole
// drive periods. Rounding each short arc to its own period causes speed dips.
inline Curve sample(const Curve & curve, const Limits & limits, double width, Velocity entry)
{
  const size_t n = curve.size();
  const double ds = std::abs(curve.front().travel);
  std::vector<double> speed(n + 1, limits.speed);
  const double entry_speed = peak(entry, width);
  const auto first = curve.front();
  const double f = peak({first.travel, first.turn}, width);
  const double incoming = entry_speed > 0 ?
    junction({entry.v / entry_speed, entry.w / entry_speed},
      {first.travel / f, first.turn / f}, width) : 0;
  speed.front() = std::min(entry_speed, incoming) * ds / f;
  speed.back() = 0;
  const double a = std::min(limits.deceleration, wheel_acceleration);
  for (size_t i = 0; i < n; ++i) {
    const double k = std::abs(curve[i].turn) / ds;
    const double factor = 1 + width * k / 2;
    double cap = std::min(1.5 / factor, limits.speed);
    if (k > 0) {
      cap = std::min({cap, limits.rotation / k, std::sqrt(limits.centrifugal / k)});
    }
    if (i) {
      // Reserve a stop when an inner wheel must reverse direction.
      for (double offset : {-width / 2, width / 2}) {
        if ((curve[i].travel + offset * curve[i].turn) *
          (curve[i - 1].travel + offset * curve[i - 1].turn) < 0) {speed[i] = 0;}
      }
      // The normalized inner wheel rate changes by width * dk / factor².
      // At speed v the next command is v * arc_time metres away.
      const double dk = std::abs(curve[i].turn - curve[i - 1].turn) / (ds * ds);
      if (dk > 0) {
        cap = std::min(cap, std::sqrt(.008 * factor / (width * dk * arc_time)));
      }
    }
    speed[i] = std::min(speed[i], cap);
    speed[i + 1] = std::min(speed[i + 1], cap);
  }
  auto ramp = [&](size_t i) {
      return 2 * a * ds / (1 + width * std::abs(curve[i].turn) / (2 * ds));
    };
  for (size_t i = 0; i < n; ++i) {
    speed[i + 1] = std::min(speed[i + 1], std::sqrt(speed[i] * speed[i] + ramp(i)));
  }
  for (size_t i = n; i-- > 0;) {
    speed[i] = std::min(speed[i], std::sqrt(speed[i + 1] * speed[i + 1] + ramp(i)));
  }
  double total = 0;
  for (size_t i = 0; i < n; ++i) {
    if (speed[i] + speed[i + 1] <= 0) {return {};}
    total += 2 * ds / (speed[i] + speed[i + 1]);
  }
  if (!(total > 0 && total < 3600)) {return {};}
  const int count = int(std::ceil(total / arc_time));
  Curve result;
  size_t i = 0;
  double time = 0, yaw = 0, last_yaw = 0, last_s = 0;
  for (int j = 1; j <= count; ++j) {
    const double t = total * j / count;
    while (i + 1 < n) {
      const double dt = 2 * ds / (speed[i] + speed[i + 1]);
      if (time + dt >= t) {break;}
      time += dt;
      yaw += curve[i++].turn;
    }
    const double dt = t - time;
    const double acceleration = (speed[i + 1] * speed[i + 1] - speed[i] * speed[i]) / (2 * ds);
    const double u = dt * (speed[i] + acceleration * dt / 2) / ds;
    const double s = (i + u) * curve.front().travel;
    const double heading = yaw + u * curve[i].turn;
    result.push_back({s - last_s, heading - last_yaw});
    last_s = s;
    last_yaw = heading;
  }
  return result;
}

// Compare with the exact fit and retain it if rounding is blocked, slower
// or inaccurate. Never round across a requested pivot or a direction change.
inline void roundFit(const Curve & curve, const std::vector<Pose> & path, Pose start,
  const Limits & limits, double width, Velocity entry, const Blocked & blocked,
  size_t first, std::vector<Piece> & pieces, Pose & end)
{
  if (curve.size() < 2) {return;}
  for (size_t i = 1; i < path.size(); ++i) {
    if (distance(path[i - 1], path[i]) < .0001 &&
      std::abs(angle(path[i].yaw - path[i - 1].yaw)) > 1e-5) {return;}
  }
  Pose goal{};
  double length = 0;
  for (auto part : curve) {
    length += std::abs(part.travel);
    goal = part.at(goal);
  }
  // Bound work under the costmap lock. Keep short manoeuvres on the precise fit.
  if (length < .25 || length > 50 || first >= pieces.size()) {return;}
  const double tolerance = std::min(.10, limits.max_deviation);
  const size_t leg = pieces[first].leg;
  for (double radius : {.36, .28, .16}) {
    auto shape = smooth(curve, length, radius);
    if (!align(shape, goal)) {continue;}
    auto commands = sample(shape, limits, width, entry);
    if (commands.empty() || commands.size() >= pieces.size() - first ||
      !align(commands, goal)) {continue;}
    double travel = 0;
    bool valid = true;
    for (auto & cmd : commands) {
      const Velocity v{float(cmd.travel / arc_time), float(cmd.turn / arc_time)};
      if (std::abs(v.v) > limits.speed + 1e-7 || std::abs(v.w) > limits.rotation + 1e-7 ||
        std::abs(v.v * v.w) > limits.centrifugal + 1e-7 || peak(v, width) > 1.5 ||
        peak(v, width) < 1e-6) {valid = false; break;}
      cmd = {v.v * arc_time, v.w * arc_time};
      travel += std::abs(cmd.travel);
    }
    double error = 0;
    if (!valid || !follows(commands, start, path, 0, path.size() - 1, error, tolerance) ||
      !clear(start, commands, blocked)) {continue;}
    Pose pose = start;
    pieces.resize(first);
    for (auto cmd : commands) {
      pieces.push_back({pose, {cmd.travel / arc_time, cmd.turn / arc_time}, leg, travel});
      pose = cmd.at(pose);
      travel -= std::abs(cmd.travel);
    }
    end = pose;
    return;
  }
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

// Search around commanded progress. Searching from the start on each tick
// can pick an earlier branch after a hairpin, especially after a jump.
struct Projection {size_t edge; Pose point;};
inline Projection project(
  const std::vector<Pose> & points, Pose pose, Projection anchor, double window)
{
  size_t first = anchor.edge;
  double behind = distance(anchor.point, points[first]);
  while (first && behind <= window) {
    behind += distance(points[first], points[first - 1]);
    --first;
  }
  Projection best = anchor;
  double along = -behind, best_along = 0;
  for (size_t i = first; i + 1 < points.size() && along <= window; ++i) {
    const auto a = points[i], b = points[i + 1];
    const double ds = distance(a, b);
    if (ds < .0001) {continue;}
    const double t = std::clamp(((pose.x - a.x) * (b.x - a.x) +
          (pose.y - a.y) * (b.y - a.y)) / (ds * ds),
      std::clamp((-window - along) / ds, 0., 1.), std::clamp((window - along) / ds, 0., 1.));
    const auto p = interpolate(a, b, t);
    const double delta = distance(p, pose) - distance(best.point, pose);
    const double travel = std::abs(along + t * ds);
    if (delta < -1e-9 || (std::abs(delta) <= 1e-9 && travel < best_along)) {
      best = {i, p};
      best_along = travel;
    }
    along += ds;
  }
  return best;
}

// Shift the local reference, never the stored leg. A cubic fade has zero
// slope at both ends. Stop fading at an explicit pivot or the leg boundary.
inline void blend(std::vector<Pose> & path, Pose start, int direction)
{
  const double dx = start.x - path.front().x, dy = start.y - path.front().y;
  const double error = std::hypot(dx, dy);
  if (error <= corridor) {return;}
  double length = 0;
  // Spread larger offsets over more travel to limit the steering angle.
  const double reach = std::max(.45, 5 * error);
  for (size_t i = 1; i < path.size() && length < reach; ++i) {
    const double ds = distance(path[i - 1], path[i]);
    if (ds < .0001) {break;}
    length += ds;
  }
  length = std::min(length, reach);
  std::vector<Pose> result{start};
  double travel = 0;
  for (size_t i = 1; i < path.size(); ++i) {
    if (travel >= length) {
      result.insert(result.end(), path.begin() + i, path.end());
      break;
    }
    const auto a = path[i - 1], b = path[i];
    const double ds = distance(a, b);
    // Sample sparse edges too, so the fitter sees the curved return.
    const double span = std::min(length - travel, ds);
    const int count = std::max(1, int(std::ceil(span / .075)));
    for (int j = 1; j <= count; ++j) {
      const double step = span * j / count;
      auto p = interpolate(a, b, step / ds);
      const double u = (travel + step) / length;
      const double weight = (1 - u) * (1 - u) * (1 + 2 * u);
      const double slope = direction * 6 * u * (u - 1) / length;
      p.x += weight * dx;
      p.y += weight * dy;
      p.yaw = std::atan2(std::sin(p.yaw) + slope * dy, std::cos(p.yaw) + slope * dx);
      result.push_back(p);
    }
    if (ds > span + 1e-9) {result.push_back(b);}
    travel += ds;
  }
  path.swap(result);
}
}  // namespace fit

class FittedTracker
{
  std::shared_ptr<const std::vector<fit::Leg>> legs_;
  std::shared_ptr<const std::vector<fit::Piece>> plan_;
  size_t next_ = 0;
  size_t leg_ = 0;
  Pose end_{};
  fit::Projection anchor_{};
  double window_ = .15;

public:
  FittedTracker() = default;
  explicit FittedTracker(const std::vector<Pose> & path)
  : legs_(std::make_shared<const std::vector<fit::Leg>>(fit::legs(path)))
  {
    if (!path.empty()) {anchor_.point = path.front();}
  }

  bool done() const {return plan_ && next_ == plan_->size();}
  double remaining() const {return plan_ && !done() ? plan_->at(next_).remaining : 0;}
  void invalidate() {plan_.reset(); next_ = 0;}

  double offset(Pose pose) const
  {
    return plan_ ? fit::distance(pose, done() ? end_ : plan_->at(next_).start) : 0.;
  }

  double deviation(Pose pose) const
  {
    if (!legs_ || legs_->empty()) {return INFINITY;}
    return fit::distance(pose, fit::project(legs_->at(leg_).points, pose, anchor_, window_).point);
  }

  bool prepare(Pose pose, const Limits & limits, double width, const fit::Blocked & check,
    Velocity incoming = {})
  {
    window_ = limits.max_deviation;
    if (deviation(pose) > limits.max_deviation + 1e-9) {return false;}
    if (plan_) {
      const auto expected = done() ? end_ : plan_->at(next_).start;
      if (fit::distance(expected, pose) < std::min(.0015, limits.xy) &&
        std::abs(angle(expected.yaw - pose.yaw)) < std::min(.003, limits.yaw)) {return true;}
    }
    auto plan = std::make_shared<std::vector<fit::Piece>>();
    // Distant geometry is provisional outside the rolling local costmap.
    // Always check the full execution horizon again before enqueueing.
    auto blocked = [&](Pose p) {return fit::distance(p, pose) < 1. && check(p);};
    Pose start = pose;
    for (size_t i = leg_; i < legs_->size(); ++i) {
      const auto & leg = legs_->at(i);
      const auto projection = i == leg_ ? fit::project(leg.points, start, anchor_, window_) :
        fit::Projection{0, leg.points.front()};
      std::vector<Pose> path(leg.points.begin() + projection.edge, leg.points.end());
      path.front() = projection.point;
      if (path.size() == 1) {path.push_back(path.front());}
      int direction = leg.direction;
      if (!direction && fit::distance(start, path.back()) > limits.xy) {
        const auto goal = path.back();
        direction = (goal.x - start.x) * std::cos(start.yaw) +
          (goal.y - start.y) * std::sin(start.yaw) < 0 ? -1 : 1;
      }
      const auto reference = path;
      const auto begin = plan->size();
      const auto entry = i == leg_ ? incoming : Velocity{};
      const auto origin = start;
      if (i == leg_) {fit::blend(path, start, direction);}
      auto curve = fit::Fitter(path, direction, width, blocked).fit(start);
      if (!curve || !fit::encode(*curve, start, i, limits, width, *plan,
        i + 1 == legs_->size(), entry)) {
        return false;
      }
      fit::roundFit(*curve, reference, origin, limits, width, entry, blocked, begin, *plan, start);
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
    const auto & points = legs_->at(p.leg).points;
    if (leg_ != p.leg) {anchor_ = {0, points.front()};}
    leg_ = p.leg;
    anchor_ = fit::project(points, predict(p.start, p.velocity, arc_time), anchor_, window_);
    return p.velocity;
  }
};
}  // namespace arips_controller
