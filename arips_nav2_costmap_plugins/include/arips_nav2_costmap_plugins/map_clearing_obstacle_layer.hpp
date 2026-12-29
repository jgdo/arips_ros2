#ifndef ARIPS_NAV2_COSTMAP_PLUGINS__MAP_CLEARING_OBSTACLE_LAYER_HPP_
#define ARIPS_NAV2_COSTMAP_PLUGINS__MAP_CLEARING_OBSTACLE_LAYER_HPP_

#include <cstdint>
#include <unordered_map>

#include "nav2_costmap_2d/obstacle_layer.hpp"

namespace arips_nav2_costmap_plugins
{

/**
 * @class MapClearingObstacleLayer
 * @brief Nav2 obstacle layer that also removes outdated obstacles of the static map.
 *
 * A lethal cell of the layers before this one is removed once the sensor has seen through it
 * in min_views costmap updates, unless the sensor marks an obstacle within keep_distance.
 * It returns cleared_time seconds after it was last seen free. Place this layer directly after
 * the static layer: whatever comes later in the plugin list cannot be cleared.
 *
 * Cells between two beams count as seen free if both sides are, up to 3 cm away. Without this,
 * map obstacles stay in the gaps of a fine costmap while the robot stands still.
 *
 * Sensor obstacles within merge_distance of a remaining map obstacle are taken for that
 * obstacle and not marked. Otherwise rounding to cells and small localization errors mark every
 * wall twice and close narrow passages.
 */
class MapClearingObstacleLayer : public nav2_costmap_2d::ObstacleLayer
{
public:
  void onInitialize() override;

  void updateBounds(
    double robot_x, double robot_y, double robot_yaw,
    double * min_x, double * min_y,
    double * max_x, double * max_y) override;

  void updateCosts(
    nav2_costmap_2d::Costmap2D & master_grid,
    int min_i, int min_j, int max_i, int max_j) override;

  void matchSize() override;

  void reset() override;

private:
  struct View
  {
    int count{0};
    double last{0.0};
  };

  // Cells keep their key while a rolling window moves over them.
  int64_t key(int mx, int my) const
  {
    return (static_cast<int64_t>(my) + shift_y_) * (int64_t{1} << 32) + mx + shift_x_;
  }
  bool obstacleNear(int mx, int my) const;
  bool seenFree(int mx, int my) const;
  void mergeWithMap(
    const nav2_costmap_2d::Costmap2D & map, int min_i, int min_j, int max_i, int max_j);

  int min_views_{3};
  double keep_distance_{0.1};
  double cleared_time_{60.0};
  double merge_distance_{0.0};

  std::unordered_map<int64_t, View> views_;
  int64_t shift_x_{0};
  int64_t shift_y_{0};
};

}  // namespace arips_nav2_costmap_plugins

#endif  // ARIPS_NAV2_COSTMAP_PLUGINS__MAP_CLEARING_OBSTACLE_LAYER_HPP_
