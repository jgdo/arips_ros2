#pragma once

#include "biarc.hpp"

namespace arips_controller::fit
{
// Average curvature over a moving window in metres. Reflect samples at
// both ends so the filter preserves total turn, including the final bend.
inline Curve smooth(const Curve & input, double length, double radius)
{
  const int n = int(std::ceil(length / .01));
  const double ds = length / n;
  const int span = std::min(n - 1, int(std::round(radius / ds)));
  std::vector<double> turns(n);
  double position = 0;
  for (auto p : input) {
    const double end = position + std::abs(p.travel);
    if (!p.travel) {
      turns[std::min(n - 1, int(position / ds))] += p.turn;
      continue;
    }
    for (int i = std::min(n - 1, int(position / ds)); i < n && i * ds < end; ++i) {
      const double overlap = std::min(end, (i + 1) * ds) - std::max(position, i * ds);
      turns[i] += p.turn * overlap / std::abs(p.travel);
    }
    position = end;
  }
  auto turn = [&](int i) {return turns[i < 0 ? -1 - i : i >= n ? 2 * n - 1 - i : i];};
  double sum = 0;
  for (int i = -span; i < span; ++i) {sum += turn(i);}
  Curve result;
  for (int i = 0; i < n; ++i) {
    sum += turn(i + span);
    result.push_back({std::copysign(ds, input.front().travel), sum / (2 * span + 1)});
    sum -= turn(i - span);
  }
  return result;
}

// Restore the exact endpoint after smoothing or time sampling. Scaling
// travel moves the endpoint along the chord. A smooth heading offset
// with zero endpoints moves it sideways without changing the final yaw.
inline bool align(Curve & curve, Pose goal, bool preserve_entry = false)
{
  const double chord2 = goal.x * goal.x + goal.y * goal.y;
  if (chord2 < .0001) {return false;}
  for (int iteration = 0; iteration < 6; ++iteration) {
    Pose p{};
    double dx = 0, dy = 0, length = 0;
    for (auto part : curve) {length += part.travel;}
    // With a moving parent, keep the heading correction flat at entry.
    auto weightAt = [preserve_entry](double t) {
        return preserve_entry ? 6.75 * t * t * (1 - t) : 4 * t * (1 - t);
      };
    double s = 0;
    for (auto part : curve) {
      auto q = part.at(p);
      const double t = (s + .5 * part.travel) / length;
      const double weight = weightAt(t);
      dx -= weight * (q.y - p.y);
      dy += weight * (q.x - p.x);
      p = q;
      s += part.travel;
    }
    if (distance(p, goal) < 1e-8) {return std::abs(p.yaw - goal.yaw) < 1e-7;}
    const double det = p.x * dy - p.y * dx;
    if (std::abs(det) < .01 * chord2) {return false;}
    const double yaw = (p.x * goal.y - p.y * goal.x) / det;
    const double scale = (goal.x * dy - goal.y * dx) / det;
    if (!(scale > .85 && scale < 1.15 && std::abs(yaw) < .5)) {return false;}
    s = 0;
    double previous = 0;
    for (auto & part : curve) {
      s += part.travel;
      const double t = s / length;
      const double offset = yaw * weightAt(t);
      part.turn += offset - previous;
      part.travel *= scale;
      previous = offset;
    }
  }
  return false;
}
}  // namespace arips_controller::fit
