#pragma once

#include "fitted_tracker.hpp"
#include <string>

namespace arips_controller
{
struct TrackingParams
{
  // Speed limits, in metres, seconds and radians.
  double max_vel = .3, max_rot_vel = 1.15, max_centrifugal_accel = .2;
  double deceleration = .6, rot_acceleration = 1.5;
  // Close to obstacles, measured from the robot center: near_obstacle_speed up
  // to near_obstacle_distance, max_vel from clear_obstacle_distance.
  double near_obstacle_speed = .10;
  double near_obstacle_distance = .30, clear_obstacle_distance = .40;
  double wheel_acceleration = 1., brake_acceleration = 2.;
  double wheel_distance = .324;
  double goal_slowdown_distance = .35, goal_crawl_distance = .05;
  double goal_approach_speed = .05, goal_approach_rot_vel = .5;
  // Largest distance between the smoothed path and the planned one.
  double smoothing_tolerance = .03;
  // Steering feedback. The error decays over roughly this much travel.
  double convergence_distance = .20, feedback_fade_distance = .10;
  double max_lateral_error = .06, max_feedback_curvature = 3.;
  double align_angle = .5;
  // Localization corrections are fed into the steering with this time constant.
  double correction_time = .5, max_correction = .10;
  // Goals closer than this only change the heading.
  double min_travel = .03;
  double goal_xy_tolerance = .08, goal_yaw_tolerance = .0523599;
  double pivot_tolerance = .01, max_deviation = .15;
  double latency = .05, period = .04;
};

namespace ref
{
inline double wheelPeak(double v, double w, double width)
{
  return std::abs(v) + std::abs(w) * width / 2;
}

struct Piece
{
  fit::Primitive motion;
  Pose start;
  double s;          // unsigned travel from the leg start to the piece start
  double curvature;  // heading change per metre of unsigned travel
  double speed = 0;  // allowed at the piece start
};

// Motion between two stops. Direction 0 is a turn in place.
struct Leg
{
  int direction = 0;
  double turn = 0, length = 0;
  Pose end{};
  bool final = false;
  std::vector<Piece> pieces;

  size_t index(double s) const
  {
    const auto it = std::upper_bound(pieces.begin(), pieces.end(), s,
      [](double value, const Piece & p) {return value < p.s;});
    return it == pieces.begin() ? 0 : size_t(it - pieces.begin()) - 1;
  }

  Pose pose(double s) const
  {
    const auto & p = pieces[index(s)];
    return p.motion.at(p.start, std::clamp((s - p.s) / std::abs(p.motion.travel), 0., 1.));
  }

  // Interpolate between piece centres so the wheels see no steps.
  double curvature(double s) const
  {
    const size_t i = index(s);
    const auto & p = pieces[i];
    const double ds = std::abs(p.motion.travel), t = (s - p.s) / ds - .5;
    const size_t j = t < 0 ? (i ? i - 1 : i) : std::min(i + 1, pieces.size() - 1);
    const double gap = (ds + std::abs(pieces[j].motion.travel)) / 2;
    return std::lerp(p.curvature, pieces[j].curvature, std::clamp(std::abs(t) * ds / gap, 0., 1.));
  }

  double speed(double s) const
  {
    const size_t i = index(s);
    const auto & p = pieces[i];
    const double u = std::clamp((s - p.s) / std::abs(p.motion.travel), 0., 1.);
    const double next = i + 1 < pieces.size() ? pieces[i + 1].speed : 0;
    return std::sqrt(std::lerp(p.speed * p.speed, next * next, u));
  }
};

// Speeds depend on position only. A progress error therefore changes the
// current speed, never the place where the robot comes to rest.
inline void limitSpeed(Leg & leg, const TrackingParams & p)
{
  auto & pieces = leg.pieces;
  for (size_t i = 0; i < pieces.size(); ++i) {
    auto & piece = pieces[i];
    double k = std::abs(piece.curvature), v = p.max_vel, w = p.max_rot_vel;
    if (leg.final) {
      const double u = std::clamp((leg.length - piece.s - p.goal_crawl_distance) /
        (p.goal_slowdown_distance - p.goal_crawl_distance), 0., 1.);
      v = std::lerp(std::min(v, p.goal_approach_speed), v, u);
      w = std::lerp(std::min(w, p.goal_approach_rot_vel), w, u);
    }
    if (i) {
      const auto & prev = pieces[i - 1];
      k = std::max(k, std::abs(prev.curvature));
      const double ds = std::abs(piece.motion.travel + prev.motion.travel) / 2;
      const double rate = std::abs(piece.curvature - prev.curvature) / ds;
      if (rate > 0) {
        v = std::min(v, std::sqrt(p.wheel_acceleration / (rate * p.wheel_distance)));
      }
    }
    if (k > 0) {v = std::min({v, w / k, std::sqrt(p.max_centrifugal_accel / k)});}
    piece.speed = v;
  }
  double next = 0;
  for (size_t i = pieces.size(); i-- > 0;) {
    auto & piece = pieces[i];
    piece.speed = std::min(piece.speed,
      std::sqrt(next * next + 2 * p.deceleration * std::abs(piece.motion.travel)));
    next = piece.speed;
  }
}

inline double travelTime(const Leg & leg, const TrackingParams & p)
{
  double time = 0, v = 0;
  for (size_t i = 0; i < leg.pieces.size(); ++i) {
    const double ds = std::abs(leg.pieces[i].motion.travel);
    const double next = i + 1 < leg.pieces.size() ? leg.pieces[i + 1].speed : 0;
    const double u = std::min(next, std::sqrt(v * v + 2 * p.deceleration * ds));
    time += 2 * ds / std::max(v + u, 1e-3);
    v = u;
  }
  return time;
}

inline Leg moving(const fit::Curve & curve, Pose start, bool final, const TrackingParams & params)
{
  Leg leg;
  leg.direction = curve.front().travel < 0 ? -1 : 1;
  leg.final = final;
  for (auto part : curve) {
    const int n = std::max(1, int(std::ceil(std::abs(part.travel) / .01 - 1e-9)));
    const fit::Primitive step{part.travel / n, part.turn / n};
    const double ds = std::abs(step.travel);
    const Pose from = start;
    for (int i = 0; i < n; ++i) {
      leg.pieces.push_back({step, part.at(from, double(i) / n), leg.length, step.turn / ds});
      leg.length += ds;
    }
    start = part.at(from);
  }
  leg.end = start;
  limitSpeed(leg, params);
  return leg;
}
}  // namespace ref

// Immutable geometry for one goal. The last pose is the requested goal.
struct ReferencePath
{
  std::vector<ref::Leg> legs;
  Pose goal{};
  std::string error;

  static ReferencePath build(
    const std::vector<Pose> & path, const TrackingParams & params, const fit::Blocked & blocked)
  {
    ReferencePath result;
    if (path.empty()) {
      result.error = "empty path";
      return result;
    }
    result.goal = path.back();
    double travel = 0;
    for (size_t i = 1; i < path.size(); ++i) {travel += fit::distance(path[i - 1], path[i]);}
    // Moving a couple of centimetres takes two turns. Only turn to the
    // requested heading, which the tracker does at the end anyway.
    if (travel < params.min_travel) {return result;}
    const auto free = [](Pose) {return false;};
    const auto source = motions(path);
    Pose start = path.front();
    for (size_t i = 0; i < source.size(); ++i) {
      const auto & motion = source[i];
      // Slow down for the goal position even if a turn in place follows.
      const bool last = std::none_of(source.begin() + i + 1, source.end(),
        [](const Motion & m) {return m.direction != 0;});
      fit::Curve curve{{0, motion.turn}};
      if (motion.direction) {
        const double width = params.wheel_distance;
        auto fitted = fit::Fitter(motion.points, motion.direction, width, blocked).fit(start);
        // An obstacle may move away before the robot reaches it. The tracker
        // checks the footprint ahead of the robot on every cycle.
        if (!fitted) {
          fitted = fit::Fitter(motion.points, motion.direction, width, free).fit(start);
        }
        if (!fitted) {
          result.error = "path cannot be followed";
          return result;
        }
        curve = split(*fitted);
      }
      result.append(curve, start, last, params, blocked);
      start = result.legs.back().end;
    }
    if (fit::distance(start, result.goal) > 1e-4 ||
      std::abs(angle(start.yaw - result.goal.yaw)) > 1e-4)
    {
      result.error = "reference does not end at the goal";
    }
    return result;
  }

private:
  struct Motion {int direction; double turn; std::vector<Pose> points;};

  // Separate forward, reverse and in-place motion. The lattice describes a
  // turn in place as several poses at one position. Small ones only round a
  // heading, so they become part of the moving arc.
  static std::vector<Motion> motions(const std::vector<Pose> & path)
  {
    struct Node {Pose in, out; double turn;};
    std::vector<Node> nodes{{path.front(), path.front(), 0}};
    for (size_t i = 1; i < path.size(); ++i) {
      auto & node = nodes.back();
      if (fit::distance(node.in, path[i]) < 1e-4) {
        node.turn += angle(path[i].yaw - node.out.yaw);
        node.out.yaw = path[i].yaw;
      } else {
        nodes.push_back({path[i], path[i], 0});
      }
    }
    std::vector<Motion> result;
    for (size_t i = 0; i < nodes.size(); ++i) {
      auto & node = nodes[i];
      if (std::abs(node.turn) <= .15 && nodes.size() > 1) {
        node.in.yaw = node.out.yaw;
        node.turn = 0;
      }
      if (i) {
        const auto a = nodes[i - 1].out, b = node.in;
        const int direction = (b.x - a.x) * std::cos(a.yaw) + (b.y - a.y) * std::sin(a.yaw) < 0 ?
          -1 : 1;
        if (result.empty() || result.back().direction != direction) {
          result.push_back({direction, 0, {a}});
        }
        result.back().points.push_back(b);
      }
      if (node.turn) {result.push_back({0, node.turn, {}});}
    }
    return result;
  }

  // Drive a corner that is too tight for a rolling turn as turn, chord, turn.
  static fit::Curve split(const fit::Curve & curve)
  {
    fit::Curve out;
    auto pivot = [&](double turn) {
        if (std::abs(turn) < 1e-9) {return;}
        if (!out.empty() && !out.back().travel) {out.back().turn += turn;} else {
          out.push_back({0, turn});
        }
      };
    for (auto p : curve) {
      if (p.travel && std::abs(p.turn / p.travel) <= 25) {
        out.push_back(p);
      } else {
        const double half = p.turn / 2;
        pivot(half);
        if (p.travel) {out.push_back({p.travel * std::sin(half) / half, 0});}
        pivot(half);
      }
    }
    return out;
  }

  void append(const fit::Curve & curve, Pose start, bool final, const TrackingParams & params,
    const fit::Blocked & blocked)
  {
    for (size_t i = 0; i < curve.size();) {
      if (!curve[i].travel) {
        const Pose end = curve[i].at(start);
        legs.push_back({0, curve[i].turn, 0, end, final && i + 1 == curve.size(), {}});
        start = end;
        ++i;
        continue;
      }
      size_t j = i;
      while (j < curve.size() && curve[j].travel) {++j;}
      const fit::Curve run(curve.begin() + i, curve.begin() + j);
      const bool last = final && std::all_of(curve.begin() + j, curve.end(),
          [](fit::Primitive p) {return !p.travel;});
      legs.push_back(rounded(run, start, last, params, blocked));
      start = legs.back().end;
      i = j;
    }
  }

  // Spread curvature over distance when that is faster and stays close.
  static ref::Leg rounded(const fit::Curve & run, Pose start, bool final,
    const TrackingParams & params, const fit::Blocked & blocked)
  {
    auto best = ref::moving(run, start, final, params);
    const double length = best.length;
    if (run.size() < 2 || length < .05 || length > 100) {return best;}
    std::vector<Pose> exact;
    for (const auto & p : best.pieces) {exact.push_back(p.start);}
    exact.push_back(best.end);
    Pose goal{};
    for (auto p : run) {goal = p.at(goal);}
    double time = ref::travelTime(best, params);
    for (double radius : {.36, .28, .20, .14, .09, .05}) {
      auto shape = fit::smooth(run, length, radius);
      // A second, shorter window removes the corners of the curvature ramp.
      shape = fit::smooth(shape, length, radius / 2);
      if (!fit::align(shape, goal)) {continue;}
      auto leg = ref::moving(shape, start, final, params);
      const double t = ref::travelTime(leg, params);
      double error = 0;
      if (t < time && fit::follows(shape, start, exact, 0, exact.size() - 1, error,
        params.smoothing_tolerance) && fit::clear(start, shape, blocked))
      {
        time = t;
        best = std::move(leg);
      }
    }
    return best;
  }
};
}  // namespace arips_controller
