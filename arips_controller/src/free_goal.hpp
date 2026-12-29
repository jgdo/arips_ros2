#pragma once

#include "motion.hpp"

namespace arips_controller
{
// Free poses around an occupied goal, nearest first. They keep its heading.
template<typename Blocked>
std::vector<Pose> freeGoals(Pose goal, double reach, Blocked && blocked)
{
  constexpr double step = .01;
  const int n = static_cast<int>(reach / step + 1e-6);
  std::vector<Pose> poses;
  for (int i = -n; i <= n; ++i) {
    for (int j = -n; j <= n; ++j) {
      const Pose pose{goal.x + i * step, goal.y + j * step, goal.yaw};
      if ((i || j) && i * i + j * j <= n * n && !blocked(pose)) {poses.push_back(pose);}
    }
  }
  const auto distance = [&](Pose p) {return std::hypot(p.x - goal.x, p.y - goal.y);};
  std::stable_sort(poses.begin(), poses.end(), [&](Pose a, Pose b) {
    return distance(a) < distance(b);
  });
  return poses;
}

// Whether the robot can leave or reach the pose in a straight line, forward or
// backward, with some space at the sides.
template<typename Blocked>
bool approachable(Pose goal, Blocked && blocked, double margin = 0)
{
  constexpr double length = .3, step = .02;
  const double c = std::cos(goal.yaw), s = std::sin(goal.yaw);
  for (int direction : {-1, 1}) {
    bool free = true;
    for (double side : {0., -margin, margin}) {
      for (double d = 0; free && d <= length; d += step) {
        const double x = direction * d;
        free = !blocked(Pose{goal.x + c * x - s * side, goal.y + s * x + c * side, goal.yaw});
      }
    }
    if (free) {return true;}
  }
  return false;
}
}  // namespace arips_controller
