#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "nav2_mppi_controller/critic_function.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace mppi::critics
{
// Compare each predicted pose with the nearest point on the local polyline.
// Interpolate the planner's yaw independently of the direction of travel.
class LatticeTrackingCritic : public CriticFunction
{
  struct Segment
  {
    float x, y, dx, dy, inverse_length_squared, yaw, dyaw;
  };

  static float wrap(float angle)
  {
    return std::remainder(angle, 6.28318530718f);
  }

public:
  void initialize() override
  {
    auto param = parameters_handler_->getParamGetter(name_);
    param(distance_weight_, "distance_weight", 90.0f);
    param(heading_weight_, "heading_weight", 5.0f);
  }

  void score(CriticData & data) override
  {
    if (!enabled_) {
      return;
    }
    const auto & path = data.path;
    std::vector<Segment> segments;
    segments.reserve(path.x.size());
    for (Eigen::Index i = 1; i < path.x.size(); ++i) {
      const float dx = path.x(i) - path.x(i - 1);
      const float dy = path.y(i) - path.y(i - 1);
      const float length_squared = dx * dx + dy * dy;
      if (length_squared > 1e-8f) {
        segments.push_back({
          path.x(i - 1), path.y(i - 1), dx, dy, 1.0f / length_squared,
          path.yaws(i - 1), wrap(path.yaws(i) - path.yaws(i - 1))});
      }
    }
    // GoalCritic and GoalAngleCritic handle a stationary pivot.
    if (segments.empty()) {
      return;
    }

    const auto & t = data.trajectories;
    const float scale = 1.0f / ((t.x.cols() + 1) / 2);
    for (Eigen::Index col = t.x.cols() - 1; col >= 0; col -= 2) {
      for (Eigen::Index row = 0; row < t.x.rows(); ++row) {
        float nearest = std::numeric_limits<float>::max();
        float yaw = 0.0f;
        for (const auto & s : segments) {
          const float x = t.x(row, col) - s.x;
          const float y = t.y(row, col) - s.y;
          const float u = std::clamp(
            (x * s.dx + y * s.dy) * s.inverse_length_squared, 0.0f, 1.0f);
          const float ex = x - u * s.dx;
          const float ey = y - u * s.dy;
          const float squared = ex * ex + ey * ey;
          if (squared < nearest) {
            nearest = squared;
            yaw = s.yaw + u * s.dyaw;
          }
        }
        data.costs(row) += scale * (
          distance_weight_ * std::sqrt(nearest) +
          heading_weight_ * std::abs(wrap(t.yaws(row, col) - yaw)));
      }
    }
  }

private:
  float distance_weight_, heading_weight_;
};
}  // namespace mppi::critics

PLUGINLIB_EXPORT_CLASS(mppi::critics::LatticeTrackingCritic, mppi::critics::CriticFunction)
