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
}  // namespace arips_controller
