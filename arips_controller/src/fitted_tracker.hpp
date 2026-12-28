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

// The goal envelope uses unsigned centreline travel, including on reverse
// legs. A terminal pivot has zero travel but still needs the yaw-rate cap.
inline Velocity envelope(const Limits & limits, double remaining, bool final)
{
  if (!final) {return {limits.speed, limits.rotation};}
  const double u = std::clamp((remaining - limits.goal_crawl_distance) /
    (limits.slowdown_distance - limits.goal_crawl_distance), 0., 1.);
  return {std::lerp(std::min(limits.speed, limits.approach_speed), limits.speed, u),
    std::lerp(std::min(limits.rotation, limits.approach_rotation), limits.rotation, u)};
}

// A command lasts a whole drive period. Bound it at the far end of its
// travel too, so a period crossing into the crawl cannot carry cruise speed.
inline Velocity periodLimit(const Limits & limits, double remaining, bool final)
{
  const auto cap = envelope(limits, remaining, final);
  return envelope(limits, remaining - arc_time * cap.v, final);
}

// Use faster-wheel distance as the profile coordinate, including on pivots.
// Subdivide the approach for braking, but round time only once per primitive.
inline bool encode(
  const Curve & curve, Pose & pose, size_t leg, const Limits & limits,
  double width, std::vector<Piece> & pieces, bool final = true, Velocity incoming = {})
{
  const double a = std::min(wheel_acceleration, limits.deceleration);
  struct Run {Velocity unit; double length, cap; size_t primitive;};
  std::vector<Run> runs;
  double travel = 0;
  for (auto p : curve) {travel += std::abs(p.travel);}
  double left = travel;
  for (size_t i = 0; i < curve.size(); ++i) {
    const auto p = curve[i];
    const double length = peak({p.travel, p.turn}, width);
    if (!(length > 0 && std::isfinite(length))) {return false;}
    const Velocity unit{p.travel / length, p.turn / length};
    double cap = 1.5;
    if (unit.v && unit.w) {
      cap = std::min(cap, std::sqrt(limits.centrifugal / std::abs(unit.v * unit.w)));
    }
    const double distance = std::abs(p.travel);
    const double zone = std::clamp(limits.slowdown_distance + arc_time * limits.speed -
      (left - distance), 0., distance);
    // A very large configured zone must not cause unbounded subdivision.
    const int count = final ? int(std::clamp(std::ceil(zone / .005), 1., 1000.)) : 1;
    for (int j = 0; j < count; ++j) {
      // Keep the entire cruise portion of a long straight in the first run.
      const double tail = count == 1 ? 0 : zone * (count - 1 - j) / count;
      const double ds = count == 1 ? length :
        (j ? zone / count : distance - tail) / std::abs(unit.v);
      const auto limit = periodLimit(limits, left - distance + tail, final);
      double top = cap;
      if (unit.v) {
        const double linear = !final && travel <= limits.segment_end_crawl_distance ?
          std::min(limits.min_speed, limit.v) : limit.v;
        top = std::min(top, linear / std::abs(unit.v));
      }
      if (unit.w) {top = std::min(top, limit.w / std::abs(unit.w));}
      if (!(top > 0)) {return false;}
      runs.push_back({unit, ds, top, i});
    }
    left -= distance;
  }

  std::vector<double> speed(runs.size() + 1);
  const double u = peak(incoming, width);
  if (!runs.empty() && u > 0) {
    speed.front() = std::min({runs.front().cap, u,
      junction({incoming.v / u, incoming.w / u}, runs.front().unit, width)});
  }
  for (size_t i = 1; i < runs.size(); ++i) {
    const auto & prev = runs[i - 1];
    speed[i] = std::min({prev.cap, runs[i].cap, junction(prev.unit, runs[i].unit, width),
        std::sqrt(speed[i - 1] * speed[i - 1] + 2 * a * prev.length)});
  }
  for (size_t i = runs.size(); i-- > 0;) {
    speed[i] = std::min(speed[i],
      std::sqrt(speed[i + 1] * speed[i + 1] + 2 * a * runs[i].length));
  }

  struct Ramp {double top, up, down, duration;};
  std::vector<Ramp> ramps;
  for (size_t i = 0; i < runs.size(); ++i) {
    const auto & run = runs[i];
    const double v = speed[i], w = speed[i + 1];
    const double top = std::min(run.cap, std::sqrt(a * run.length + (v * v + w * w) / 2));
    const double up = (top - v) / a, down = (top - w) / a;
    ramps.push_back({top, up, down, (run.length + a * (up * up + down * down) / 2) / top});
  }
  size_t r = 0;
  for (size_t i = 0; i < curve.size(); ++i) {
    double total = 0;
    size_t end = r;
    while (end < runs.size() && runs[end].primitive == i) {total += ramps[end++].duration;}
    if (!(total < 3600)) {return false;}
    const int count = std::max(1, int(std::ceil(total / arc_time - 1e-10)));
    const Pose start = pose;
    const auto unit = runs[r].unit;
    double base = 0, time = 0, last = 0;
    for (int j = 1; j <= count; ++j) {
      const double target = total * j / count;
      while (r + 1 < end && target > time + ramps[r].duration) {
        base += runs[r].length;
        time += ramps[r++].duration;
      }
      const auto [top, up, down, dt] = ramps[r];
      const double t = target - time;
      double position = base;
      if (t <= up) {position += t * (speed[r] + a * t / 2);}
      else if (t < dt - down) {position += top * t - a * up * up / 2;}
      else {position += runs[r].length - (dt - t) * (speed[r + 1] + a * (dt - t) / 2);}
      const double ds = position - last;
      last = position;
      const Velocity cmd{float(unit.v * ds / arc_time), float(unit.w * ds / arc_time)};
      if (peak(cmd, width) < 1e-6) {return false;}
      pieces.push_back({pose, cmd, leg, travel});
      pose = predict(pose, cmd, arc_time);
      travel -= std::abs(cmd.v) * arc_time;
    }
    r = end;
    const auto exact = curve[i].at(start);
    if (distance(pose, exact) > 1e-6 || std::abs(angle(pose.yaw - exact.yaw)) > 1e-6) {
      return false;
    }
  }
  return true;
}

// Plan in distance first, then integrate the resulting motion over whole
// drive periods. Rounding each short arc to its own period causes speed dips.
inline Curve sample(
  const Curve & curve, const Limits & limits, double width, Velocity entry, bool final)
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
    const auto limit = periodLimit(limits, (n - i - 1) * ds, final);
    double cap = std::min(1.5 / factor, limit.v);
    if (k > 0) {
      cap = std::min({cap, limit.w / k, std::sqrt(limits.centrifugal / k)});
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

// Match the parent's curvature, then fade the heading correction to zero
// over 20-60 cm. Leave space to align the endpoint on short approaches.
inline void matchEntry(Curve & shape, Velocity entry)
{
  const double ds = shape.front().travel;
  const double delta = ds * entry.w / entry.v - shape.front().turn;
  const double reach = std::clamp(shape.size() * std::abs(ds) - .40, .20, .60);
  const size_t n = std::min(shape.size(), size_t(std::ceil(reach / std::abs(ds))));
  double previous = 0;
  for (size_t i = 1; i <= n; ++i) {
    const double fade = double(n - i) / (n - 1);
    const double offset = delta * i * fade * fade;
    shape[i - 1].turn += offset - previous;
    previous = offset;
  }
}

// Charge a half second for an abrupt speed drop or inner-wheel reversal.
// This permits a slightly longer smooth fit without rewarding a slow crawl.
inline int disruption(Velocity a, Velocity b, double width)
{
  if (std::abs(a.v) - std::abs(b.v) > .07) {return 1;}
  for (double offset : {-width / 2, width / 2}) {
    if ((a.v + offset * a.w) * (b.v + offset * b.w) < 0) {return 1;}
  }
  return 0;
}

// Only replace an exact fit with a checked, continuous alternative.
inline void roundFit(const Curve & curve, const std::vector<Pose> & path, Pose start,
  const Limits & limits, double width, Velocity entry, const Blocked & blocked,
  size_t first, std::vector<Piece> & pieces, Pose & end, bool final)
{
  if (curve.empty() || (curve.size() < 2 && !entry.v)) {return;}
  bool blended_arrival = false;
  size_t first_move = 1, last_move = path.size() - 1;
  while (first_move < path.size() && distance(path[first_move - 1], path[first_move]) < .0001) {
    ++first_move;
  }
  while (last_move && distance(path[last_move - 1], path[last_move]) < .0001) {--last_move;}
  for (size_t i = 1; i < path.size(); ++i) {
    if (distance(path[i - 1], path[i]) < .0001 &&
      std::abs(angle(path[i].yaw - path[i - 1].yaw)) > 1e-5)
    {
      // Multiple co-located lattice poses can describe one boundary
      // turn. Keep interior pivots and any actual in-place command intact.
      if ((i > first_move && i < last_move) ||
        std::any_of(curve.begin(), curve.end(), [](Primitive p) {return p.travel == 0;}))
      {
        return;
      }
      blended_arrival = true;
    }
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
  size_t best = pieces.size() - first;
  auto previous = entry;
  for (size_t i = first; i < pieces.size(); ++i) {
    best += 5 * disruption(previous, pieces[i].velocity, width);
    previous = pieces[i].velocity;
  }
  for (double radius : {.36, .28, .16}) {
    auto shape = smooth(curve, length, radius);
    // A tight terminal arc produces a sharp change in curvature slope at
    // the edge of the first window. Ease that transition before timing.
    if (blended_arrival) {shape = smooth(shape, length, radius * .5);}
    const bool match = entry.v * shape.front().travel > 0 && std::abs(entry.v) > .05;
    if (match) {matchEntry(shape, entry);}
    if (!align(shape, goal, match)) {continue;}
    auto commands = sample(shape, limits, width, entry, final);
    if (commands.empty() || commands.size() >= best ||
      !align(commands, goal, match)) {continue;}
    size_t cost = commands.size();
    previous = entry;
    double travel = 0;
    bool valid = true;
    for (auto & cmd : commands) {
      const Velocity v{float(cmd.travel / arc_time), float(cmd.turn / arc_time)};
      if (std::abs(v.v) > limits.speed + 1e-7 || std::abs(v.w) > limits.rotation + 1e-7 ||
        std::abs(v.v * v.w) > limits.centrifugal + 1e-7 || peak(v, width) > 1.5 ||
        peak(v, width) < 1e-6) {valid = false; break;}
      cost += 5 * disruption(previous, v, width);
      previous = v;
      cmd = {v.v * arc_time, v.w * arc_time};
      travel += std::abs(cmd.travel);
    }
    if (!valid || cost >= best) {continue;}
    double left = travel;
    for (auto cmd : commands) {
      left -= std::abs(cmd.travel);
      const auto limit = envelope(limits, left, final);
      if (std::abs(cmd.travel) > arc_time * (limit.v + 1e-7) ||
        std::abs(cmd.turn) > arc_time * (limit.w + 1e-7)) {valid = false; break;}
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

// A short lateral correction to the exact endpoint can require two large
// opposite turns. Search the goal disk for a shorter tangent-connected
// arrival. Keep at least 60% of the tolerance for subsequent drift.
inline void easeFinish(Curve & curve, const std::vector<Pose> & path, Pose start,
  int direction, const Limits & limits, const Blocked & blocked)
{
  double left = 0, turning = 0, requested = 0;
  for (size_t i = 1; i < path.size(); ++i) {
    const double ds = distance(path[i - 1], path[i]);
    if (ds < .0001 && distance(path[i], path.back()) > .0001 &&
      std::abs(angle(path[i].yaw - path[i - 1].yaw)) > 1e-5) {return;}
    requested += std::abs(angle(path[i].yaw - path[i - 1].yaw));
    left += ds;
  }
  if (left > limits.slowdown_distance || !direction) {return;}
  for (auto part : curve) {turning += std::abs(part.turn);}
  const auto goal = path.back();
  const double turn = angle(goal.yaw - start.yaw);

  const double mid = start.yaw + turn / 2;
  const double lateral = (goal.y - start.y) * std::cos(mid) - (goal.x - start.x) * std::sin(mid);
  // On a nearly straight approach, use a single constant-curvature arc
  // with the requested terminal yaw instead of steering across the goal.
  if (std::abs(turn) <= limits.refit_yaw && requested <= limits.refit_yaw &&
    std::abs(lateral) <= .4 * limits.goal_xy && std::abs(lateral) > corridor)
  {
    const double chord = (goal.x - start.x) * std::cos(mid) + (goal.y - start.y) * std::sin(mid);
    Curve direct{{chord * (turn == 0 ? 1 : .5 * turn / std::sin(.5 * turn)), turn}};
    double error = 0;
    if (direction * chord > 0 &&
      follows(direct, start, path, 0, path.size() - 1, error, std::min(.10, limits.max_deviation)) &&
      clear(start, direct, blocked)) {curve = direct; return;}
  }
  if (turning < std::max(requested, std::abs(turn)) + .35) {return;}
  const double margin = .4 * limits.goal_xy * (1 - left / limits.slowdown_distance);
  const double shift = std::clamp(lateral, -margin, margin);
  const Pose target{goal.x + shift * std::sin(mid), goal.y - shift * std::cos(mid), goal.yaw};
  for (double ratio : {1., .5, 2.}) {
    auto candidate = biarc(start, target, direction, ratio);
    if (candidate.empty()) {continue;}
    double total = 0;
    for (auto arc : candidate) {
      if (!(direction * arc.travel > 1e-6 && std::abs(arc.turn) <= pi)) {total = INFINITY; break;}
      total += std::abs(arc.turn);
    }
    double error = 0;
    if (total + .01 < turning &&
      follows(candidate, start, path, 0, path.size() - 1, error, std::min(.10, limits.max_deviation)) &&
      clear(start, candidate, blocked))
    {
      curve = std::move(candidate);
      turning = total;
    }
  }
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
  bool orienting_ = false, resume_translation_ = false, progressed_ = false;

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

  // A scheduled pause deliberately leaves part of the commanded translation
  // unfinished. Resume that motion even if the cut was near the endpoint.
  void pauseAt(Velocity velocity)
  {
    invalidate();
    resume_translation_ = velocity.v != 0;
  }

  bool finalLeg() const {return legs_ && leg_ + 1 == legs_->size();}
  bool samePlan(const FittedTracker & other) const {return plan_ == other.plan_;}
  Pose expected() const {return done() ? end_ : plan_->at(next_).start;}
  double offset(Pose pose) const {return plan_ ? fit::distance(pose, expected()) : 0.;}
  double yawOffset(Pose pose) const {return plan_ ? angle(pose.yaw - expected().yaw) : 0.;}

  // Applying the remaining commands at a corrected pose rigidly transforms
  // the timed endpoint. Compare that point against the actual goal.
  double goalError(Pose pose) const
  {
    if (!plan_) {return 0.;}
    const auto p = expected();
    const double dx = end_.x - p.x, dy = end_.y - p.y;
    const double c = std::cos(yawOffset(pose)), s = std::sin(yawOffset(pose));
    return fit::distance({pose.x + c * dx - s * dy, pose.y + s * dx + c * dy, 0},
      legs_->back().points.back());
  }

  double deviation(Pose pose) const
  {
    if (!legs_ || legs_->empty()) {return INFINITY;}
    return fit::distance(pose, fit::project(legs_->at(leg_).points, pose, anchor_, window_).point);
  }

  bool orienting() const {return orienting_;}

  const char * refitReason(Pose pose, const Limits & limits) const
  {
    if (!plan_) {return "no timed fit";}
    const double error = offset(pose), miss = goalError(pose);
    if (error > limits.max_deviation) {return "path deviation";}
    if (miss > limits.goal_xy) {return "predicted goal miss";}
    // Settle small heading errors at rest. A short drive between opposed
    // turns would cost more than keeping the existing timed approach.
    if (finalLeg() && remaining() <= limits.goal_xy) {return nullptr;}
    if (error > limits.refit_xy) {return "position shift";}
    if (std::abs(yawOffset(pose)) > limits.refit_yaw) {return "heading shift";}
    // Leave room to correct progress drift before the final bend. A small
    // purely lateral shift on a straight finish can simply be carried to
    // rest. Steering across it over a few centimetres would cause an S-turn.
    const double margin = .4 * limits.goal_xy;
    if (finalLeg() && remaining() <= limits.slowdown_distance &&
      remaining() > .5 * limits.slowdown_distance && error > margin && miss > margin)
    {
      const auto p = expected();
      const double along = (pose.x - p.x) * std::cos(p.yaw) + (pose.y - p.y) * std::sin(p.yaw);
      if (std::abs(along) > margin || std::abs(angle(end_.yaw - p.yaw)) > limits.refit_yaw) {
        return "approach drift";
      }
    }
    return nullptr;
  }

  bool reusable(Pose pose, const Limits & limits) const {return !refitReason(pose, limits);}

  // Proximity alone can select the outbound side of a loop or reversal.
  // Require ordered progress to the last few centimetres of the final leg.
  bool atFinalApproach(Pose pose, const Limits & limits) const
  {
    if (!legs_ || leg_ + 1 != legs_->size()) {return false;}
    const auto & points = legs_->back().points;
    const double radius = (orienting_ || progressed_) ? limits.goal_xy :
      std::min(limits.orientation_entry, limits.goal_xy);
    if (fit::distance(pose, points.back()) > radius) {return false;}
    if (orienting_ || done()) {return true;}
    double left = 0;
    auto previous = anchor_.point;
    for (size_t i = anchor_.edge + 1; i < points.size(); ++i) {
      left += fit::distance(previous, points[i]);
      if (left > limits.goal_xy) {return false;}
      previous = points[i];
    }
    return true;
  }

  bool prepare(Pose pose, const Limits & limits, double width, const fit::Blocked & check,
    Velocity incoming = {})
  {
    window_ = limits.max_deviation;
    if (deviation(pose) > limits.max_deviation + 1e-9) {return false;}
    const bool moving = peak(incoming, width) > 0;
    // Keep an executing pivot intact. Reassess the measured error at rest.
    if (moving && orienting_ && plan_) {return true;}
    if (!moving && !resume_translation_ && atFinalApproach(pose, limits)) {
      const double turn = angle(legs_->back().points.back().yaw - pose.yaw);
      auto pieces = std::make_shared<std::vector<fit::Piece>>();
      if (check(pose)) {return false;}
      if (std::abs(turn) > limits.goal_yaw) {
        const fit::Curve pivot{{0, turn}};
        if (!fit::clear(pose, pivot, check) ||
          !fit::encode(pivot, pose, leg_, limits, width, *pieces)) {return false;}
      }
      orienting_ = true;
      end_ = pose;
      plan_ = pieces;
      next_ = 0;
      return true;
    }
    if (orienting_) {
      orienting_ = false;
      invalidate();
    }
    if (reusable(pose, limits)) {return true;}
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
      if (curve && progressed_ && !resume_translation_ && i == leg_ && finalLeg()) {
        fit::easeFinish(*curve, reference, start, direction, limits, blocked);
      }
      if (!curve || !fit::encode(*curve, start, i, limits, width, *plan,
        i + 1 == legs_->size(), entry)) {
        return false;
      }
      fit::roundFit(*curve, reference, origin, limits, width, entry, blocked, begin, *plan, start,
        i + 1 == legs_->size());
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

  bool prepareSafe(Pose pose, const Limits & limits, double width, const fit::Blocked & check,
    Velocity incoming, double horizon)
  {
    const bool reuse = reusable(pose, limits) && !orienting_;
    if (!prepare(pose, limits, width, check, incoming)) {return false;}
    if (safe(pose, horizon, check)) {return true;}
    // A shifted fit can be too close to an obstacle even inside the deadband.
    // Try the precise fit from the corrected pose before declaring blockage.
    if (!reuse || orienting_) {return false;}
    invalidate();
    return prepare(pose, limits, width, check, incoming) && safe(pose, horizon, check);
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
    progressed_ = true;
    resume_translation_ = false;
    const auto & p = plan_->at(next_++);
    const auto & points = legs_->at(p.leg).points;
    if (leg_ != p.leg) {anchor_ = {0, points.front()};}
    leg_ = p.leg;
    anchor_ = fit::project(points, predict(p.start, p.velocity, arc_time), anchor_, window_);
    return p.velocity;
  }
};
}  // namespace arips_controller
