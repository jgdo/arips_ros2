#ifndef ARIPS_NAV2_COSTMAP_PLUGINS__SEMANTIC_DOOR_LAYER_HPP_
#define ARIPS_NAV2_COSTMAP_PLUGINS__SEMANTIC_DOOR_LAYER_HPP_

#include <mutex>
#include <string>
#include <vector>

#include "arips_semantic_map_msgs/msg/semantic_map.hpp"
#include "nav2_costmap_2d/layer.hpp"
#include "nav2_ros_common/lifecycle_node.hpp"

namespace arips_nav2_costmap_plugins
{

/**
 * @class SemanticDoorLayer
 * @brief Nav2 Costmap2D Layer that inpaints semantic doors from /semantic_map as LETHAL_OBSTACLE.
 *
 * Doors are kept across ClearEntireCostmap / reset() calls so normal planning and control
 * never cross door thresholds. Supports both map-frame global costmaps and rolling odom-frame
 * local costmaps via TF transformation and Liang-Barsky segment clipping.
 */
class SemanticDoorLayer : public nav2_costmap_2d::Layer
{
public:
  SemanticDoorLayer();
  ~SemanticDoorLayer() override = default;

  void onInitialize() override;

  void updateBounds(
    double robot_x, double robot_y, double robot_yaw,
    double * min_x, double * min_y,
    double * max_x, double * max_y) override;

  void updateCosts(
    nav2_costmap_2d::Costmap2D & master_grid,
    int min_i, int min_j, int max_i, int max_j) override;

  void reset() override;

  bool isClearable() override {return false;}

  void matchSize() override {}

  /**
   * @brief Directly inject a semantic map (also used by the ROS subscription callback and tests).
   */
  void setSemanticMap(const arips_semantic_map_msgs::msg::SemanticMap::ConstSharedPtr & msg);

private:
  struct DoorSegment
  {
    double x0;
    double y0;
    double x1;
    double y1;
  };

  void semanticMapCallback(
    const arips_semantic_map_msgs::msg::SemanticMap::ConstSharedPtr & msg);

  std::string semantic_map_topic_{"/semantic_map"};
  double transform_tolerance_{0.5};
  double door_thickness_{0.0};
  double door_line_extension_{0.1};  // Added at both ends, closes gaps between door and wall.

  nav2::Subscription<arips_semantic_map_msgs::msg::SemanticMap>::SharedPtr semantic_map_sub_;

  mutable std::mutex mutex_;
  arips_semantic_map_msgs::msg::SemanticMap::ConstSharedPtr semantic_map_;

  // Cached transformed segments and bounds from the most recent updateBounds() call.
  std::vector<DoorSegment> transformed_doors_;
  bool has_prev_bounds_{false};
  double prev_min_x_{0.0};
  double prev_min_y_{0.0};
  double prev_max_x_{0.0};
  double prev_max_y_{0.0};
};

}  // namespace arips_nav2_costmap_plugins

#endif  // ARIPS_NAV2_COSTMAP_PLUGINS__SEMANTIC_DOOR_LAYER_HPP_
