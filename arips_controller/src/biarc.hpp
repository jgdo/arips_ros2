#pragma once

#include "motion.hpp"
#include <functional>

namespace arips_controller::fit
{
constexpr double pi = std::numbers::pi;
constexpr double corridor = .010;
inline double distance(Pose a, Pose b) {return std::hypot(b.x - a.x, b.y - a.y);}

struct Primitive
{
  double travel, turn;
  Pose at(Pose start, double fraction = 1) const
  {
    return predict(start, {travel, turn}, fraction);
  }
};
using Curve = std::vector<Primitive>;
using Blocked = std::function<bool(Pose)>;

// The tangent at the start and the chord uniquely determine the minor arc.
inline Primitive arc(Pose a, Pose b, int direction)
{
  const double chord = distance(a, b);
  const double half = angle(std::atan2(direction * (b.y - a.y), direction * (b.x - a.x)) - a.yaw);
  return {direction * chord * (half == 0 ? 1 : half / std::sin(half)), 2 * half};
}

inline Curve biarc(Pose a, Pose b, int direction, double ratio)
{
  // End tangent distance = ratio * start tangent distance. Solve for
  // the positive root using the conjugate to avoid cancellation.
  const double ax = direction * std::cos(a.yaw), ay = direction * std::sin(a.yaw);
  const double bx = direction * std::cos(b.yaw), by = direction * std::sin(b.yaw);
  const double x = b.x - a.x, y = b.y - a.y;
  const double c = x * x + y * y, k = 2 * ratio * (1 - std::cos(a.yaw - b.yaw));
  const double dot = x * (ax + ratio * bx) + y * (ay + ratio * by);
  const double root = std::sqrt(dot * dot + k * c);
  if (k == 0 && dot <= 0) {return {};}
  const double d = dot < 0 ? (root - dot) / k : c / (root + dot);
  Pose join{a.x + (x + ratio * d * (ax - bx)) / (1 + ratio),
    a.y + (y + ratio * d * (ay - by)) / (1 + ratio), 0};
  auto first = arc(a, join, direction);
  auto back = arc(b, join, -direction);
  return {first, {-back.travel, -back.turn}};
}

// Short Dubins circle-straight-circle alternatives. Use the common
// directed tangent of the two signed-radius circles, rejecting loops.
inline Curve dubins(Pose a, Pose b, int direction, double r, double s)
{
  const double offset = direction < 0 ? pi : 0.;
  const double h = a.yaw + offset, g = b.yaw + offset;
  const double x = b.x - s * std::sin(g) - a.x + r * std::sin(h);
  const double y = b.y + s * std::cos(g) - a.y - r * std::cos(h);
  const double d = std::hypot(x, y);
  if (d <= std::abs(s - r)) {return {};}
  const double heading = std::atan2(y, x) - std::asin((s - r) / d);
  const double u = angle(heading - h), v = angle(g - heading);
  if (r * u < 0 || s * v < 0) {return {};}
  Curve result;
  if (u) {result.push_back({direction *r *u, u});}
  result.push_back({direction *std::sqrt(d * d - (s - r) * (s - r)), 0});
  if (v) {result.push_back({direction *s *v, v});}
  return result;
}

// Pair each arc with the ordered polyline by normalized travel. Split at
// both sets of boundaries. Linear interpolation error for a constant-speed
// arc is bounded by max |p''| / 8 on a unit interval.
inline bool certify(
  Primitive p, Pose start, double lo, double hi, Pose a, Pose b,
  double & worst, int depth = 0, double tolerance = corridor)
{
  const double error = std::max(distance(p.at(start, lo), a), distance(p.at(start, hi), b));
  if (error > tolerance - 1e-6) {return false;}
  const double bound = error + std::abs(p.travel * p.turn) * (hi - lo) * (hi - lo) / 8;
  if (bound <= tolerance - 1e-6 && (bound - error < .0001 || depth == 12)) {
    worst = std::max(worst, bound);
    return true;
  }
  if (depth == 12) {return false;}
  const auto mid = interpolate(a, b, .5);
  return certify(p, start, lo, (lo + hi) / 2, a, mid, worst, depth + 1, tolerance) &&
         certify(p, start, (lo + hi) / 2, hi, mid, b, worst, depth + 1, tolerance);
}

inline bool follows(
  const Curve & curve, Pose start, const std::vector<Pose> & path,
  size_t first, size_t last, double & worst, double tolerance = corridor)
{
  double length = 0, reference = 0;
  for (auto p : curve) {
    length += std::abs(p.travel);
  }
  for (size_t i = first; i < last; ++i) {
    reference += distance(path[i], path[i + 1]);
  }
  if (!reference || !length) {return false;}
  double base = 0, edge = 0;
  size_t i = first;
  for (auto p : curve) {
    const double span = std::abs(p.travel);
    const double end = base + span;
    while (i < last && edge < end) {
      const double next = edge + distance(path[i], path[i + 1]) * length / reference;
      if (next > edge) {
        const double l = std::max(edge, base), h = std::min(next, end);
        if (!certify(p, start, (l - base) / span, (h - base) / span,
          interpolate(path[i], path[i + 1], (l - edge) / (next - edge)),
          interpolate(path[i], path[i + 1], (h - edge) / (next - edge)), worst, 0, tolerance)) {return false;}
      }
      if (next > end) {break;}
      edge = next;
      ++i;
    }
    start = p.at(start);
    base = end;
  }
  return true;
}

inline bool clear(Pose a, const Curve & curve, const Blocked & blocked)
{
  for (auto p : curve) {
    const int n = std::max(1, int(std::ceil((std::abs(p.travel) + .35 * std::abs(p.turn)) / .01)));
    for (int i = 1; i <= n; ++i) {
      if (blocked(p.at(a, double(i) / n))) {return false;}
    }
    a = p.at(a);
  }
  return true;
}

class Fitter
{
  const std::vector<Pose> & path_;
  int direction_;
  double half_width_;
  Blocked blocked_;

  bool span(Pose start, size_t first, size_t last, Curve & out) const
  {
    const Pose goal = path_[last];
    const double chord = distance(start, goal);
    Curve best;
    double score = INFINITY;
    auto consider = [&](Curve candidate) {
        if (candidate.empty()) {return;}
        Pose end = start;
        double cost = 0;
        const Primitive * previous = out.empty() ? nullptr : &out.back();
        for (auto & p : candidate) {
          if (!(direction_ * p.travel > 1e-8 && std::abs(p.turn) <= pi)) {return;}
          if (previous) {
            for (double offset : {-half_width_, half_width_}) {
              const auto ratio = [offset, this](Primitive q) {
                  return (q.travel + offset * q.turn) /
                         (std::abs(q.travel) + half_width_ * std::abs(q.turn));
                };
              const double before = ratio(*previous), after = ratio(p);
              cost += (before * after < 0 ? 10 : 0) + std::abs(before - after);
            }
          }
          // Discourage near-pivots without imposing a minimum radius.
          cost += .005 * std::abs(p.turn / p.travel);
          previous = &p;
          end = p.at(end);
        }
        double error = 0;
        if (distance(end, goal) > 1e-8 || std::abs(angle(end.yaw - goal.yaw)) > 1e-8 ||
          !follows(candidate, start, path_, first, last, error)) {return;}
        // A millimetre of error carries roughly the cost of a unit
        // change in normalized wheel speed. Prefer accurate S-bends
        // over flattening one turn to save a single wheel reversal.
        cost += 15 * error / corridor;
        if (cost < score && clear(start, candidate, blocked_)) {
          score = cost;
          best = std::move(candidate);
        }
      };
    if (chord >= .0001 && direction_) {
      consider({arc(start, goal, direction_)});
      if (best.empty()) {
        consider(biarc(start, goal, direction_, 1));
        for (double r = .5; r >= 1. / 4096; r *= .5) {
          consider(biarc(start, goal, direction_, r));
          consider(biarc(start, goal, direction_, 1 / r));
        }
        if (best.empty() || score >= 10) {
          for (double radius : {half_width_, chord / 4, chord / 10, .02, .009, .004}) {
            for (double r : {-radius, radius}) {
              for (double s : {-radius, radius}) {
                consider(dubins(start, goal, direction_, r, s));
              }
            }
          }
        }
      }
    }
    if (!best.empty()) {
      out.insert(out.end(), best.begin(), best.end());
      return true;
    }
    if (last > first + 1) {
      const size_t mid = (first + last) / 2;
      return span(start, first, mid, out) && span(path_[mid], mid, last, out);
    }
    // Last resort for an isolated edge or an explicit turn in place.
    Curve fallback;
    double heading = start.yaw;
    if (chord > 1e-7 && direction_) {
      heading = std::atan2(direction_ * (goal.y - start.y), direction_ * (goal.x - start.x));
      if (std::abs(angle(heading - start.yaw)) > 1e-7) {
        fallback.push_back({0, angle(heading - start.yaw)});
      }
      fallback.push_back({direction_ *chord, 0});
    } else if (chord > corridor) {return false;}
    if (std::abs(angle(goal.yaw - heading)) > 1e-7) {
      fallback.push_back({0, angle(goal.yaw - heading)});
    }
    if (!clear(start, fallback, blocked_)) {return false;}
    out.insert(out.end(), fallback.begin(), fallback.end());
    return true;
  }

public:
  Fitter(const std::vector<Pose> & path, int direction, double width, Blocked blocked)
  : path_(path), direction_(direction), half_width_(width / 2), blocked_(std::move(blocked)) {}

  std::optional<Curve> fit(Pose start) const
  {
    Curve out;
    if (path_.empty() || distance(start, path_.front()) > corridor || blocked_(start) ||
      !span(start, 0, path_.size() - 1, out)) {return {};}
    return out;
  }
};
}  // namespace arips_controller::fit
