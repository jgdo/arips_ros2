#include <memory>
#include <string>

#include <gtest/gtest.h>

#include "arips_nav2_costmap_plugins/semantic_door_layer.hpp"
#include "arips_semantic_map_msgs/msg/door.hpp"
#include "arips_semantic_map_msgs/msg/semantic_map.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_costmap_2d/layer.hpp"
#include "nav2_costmap_2d/layered_costmap.hpp"
#include "nav2_ros_common/lifecycle_node.hpp"
#include "pluginlib/class_loader.hpp"
#include "rclcpp/rclcpp.hpp"

namespace
{

arips_semantic_map_msgs::msg::SemanticMap::SharedPtr make_single_door_map(
  const std::string & frame_id,
  double x0, double y0, double x1, double y1)
{
  auto msg = std::make_shared<arips_semantic_map_msgs::msg::SemanticMap>();
  msg->header.frame_id = frame_id;
  arips_semantic_map_msgs::msg::Door door;
  door.pivot.x = x0;
  door.pivot.y = y0;
  door.extent.x = x1;
  door.extent.y = y1;
  door.open_angle_deg = 90.0;
  msg->doors.push_back(door);
  return msg;
}

class SemanticDoorLayerTest : public ::testing::Test
{
protected:
  static void SetUpTestSuite()
  {
    if (!rclcpp::ok()) {
      rclcpp::init(0, nullptr);
    }
  }

  static void TearDownTestSuite()
  {
    if (rclcpp::ok()) {
      rclcpp::shutdown();
    }
  }
};

}  // namespace

TEST_F(SemanticDoorLayerTest, PluginlibLoadsSemanticDoorLayer)
{
  pluginlib::ClassLoader<nav2_costmap_2d::Layer> loader(
    "nav2_costmap_2d", "nav2_costmap_2d::Layer");
  auto plugin = loader.createSharedInstance("arips_nav2_costmap_plugins::SemanticDoorLayer");
  ASSERT_NE(plugin, nullptr);
  EXPECT_FALSE(plugin->isClearable());
}

TEST_F(SemanticDoorLayerTest, UpdateBoundsCostsAndResetPreservesDoors)
{
  auto node = std::make_shared<nav2::LifecycleNode>("test_semantic_door_layer_map");
  nav2_costmap_2d::LayeredCostmap layered_costmap("map", false, false);
  layered_costmap.resizeMap(40, 40, 0.05, 0.0, 0.0);

  auto tf_buffer = std::make_shared<nav2::TransformBuffer>(node->get_clock());
  auto layer = std::make_shared<arips_nav2_costmap_plugins::SemanticDoorLayer>();
  layer->initialize(&layered_costmap, "semantic_door_layer", tf_buffer.get(), node, nullptr);
  EXPECT_FALSE(layer->isClearable());
  EXPECT_TRUE(layer->isEnabled());

  // Door from (0.525, 1.025) to (1.025, 1.025) -> cells (10, 20) .. (20, 20).
  // The line is 0.1 m longer at both ends -> cells (8, 20) .. (22, 20).
  layer->setSemanticMap(make_single_door_map("map", 0.525, 1.025, 1.025, 1.025));

  double min_x = 1e30, min_y = 1e30, max_x = -1e30, max_y = -1e30;
  layer->updateBounds(0.0, 0.0, 0.0, &min_x, &min_y, &max_x, &max_y);
  EXPECT_LE(min_x, 0.525);
  EXPECT_GE(max_x, 1.025);
  EXPECT_LE(min_y, 1.025);
  EXPECT_GE(max_y, 1.025);

  auto * master = layered_costmap.getCostmap();
  layer->updateCosts(*master, 0, 0, 40, 40);
  for (unsigned int mx = 8; mx <= 22; ++mx) {
    EXPECT_EQ(master->getCost(mx, 20), nav2_costmap_2d::LETHAL_OBSTACLE);
  }
  EXPECT_EQ(master->getCost(10, 19), nav2_costmap_2d::FREE_SPACE);
  EXPECT_EQ(master->getCost(7, 20), nav2_costmap_2d::FREE_SPACE);
  EXPECT_EQ(master->getCost(23, 20), nav2_costmap_2d::FREE_SPACE);

  // Simulate ClearEntireCostmap: clear master grid and call layer->reset().
  master->resetMap(0, 0, 40, 40);
  layer->reset();
  EXPECT_EQ(master->getCost(15, 20), nav2_costmap_2d::FREE_SPACE);

  min_x = 1e30;
  min_y = 1e30;
  max_x = -1e30;
  max_y = -1e30;
  layer->updateBounds(0.0, 0.0, 0.0, &min_x, &min_y, &max_x, &max_y);
  layer->updateCosts(*master, 0, 0, 40, 40);

  // Doors must still be lethal after reset()!
  for (unsigned int mx = 8; mx <= 22; ++mx) {
    EXPECT_EQ(master->getCost(mx, 20), nav2_costmap_2d::LETHAL_OBSTACLE);
  }
}

TEST_F(SemanticDoorLayerTest, TransformsDoorsFromMapToOdomRollingWindow)
{
  auto node = std::make_shared<nav2::LifecycleNode>("test_semantic_door_layer_odom");
  nav2_costmap_2d::LayeredCostmap layered_costmap("odom", true, false);
  // 3m x 3m rolling local costmap at 0.05 m resolution (60x60 cells), origin (-1.5, -1.5).
  layered_costmap.resizeMap(60, 60, 0.05, -1.5, -1.5);

  auto tf_buffer = std::make_shared<nav2::TransformBuffer>(node->get_clock());
  // Static transform: odom <- map with translation (+1.0, -0.5).
  geometry_msgs::msg::TransformStamped tf_msg;
  tf_msg.header.frame_id = "odom";
  tf_msg.child_frame_id = "map";
  tf_msg.transform.translation.x = 1.0;
  tf_msg.transform.translation.y = -0.5;
  tf_msg.transform.rotation.w = 1.0;
  tf_buffer->setTransform(tf_msg, "test_authority", true);

  auto layer = std::make_shared<arips_nav2_costmap_plugins::SemanticDoorLayer>();
  layer->initialize(&layered_costmap, "semantic_door_layer", tf_buffer.get(), node, nullptr);

  // Door in map frame: (-1.0, 0.525) -> (-0.5, 0.525)
  // In odom frame: (0.0, 0.025) -> (0.5, 0.025)
  // In costmap cells (origin -1.5, -1.5, res 0.05): x in [30..40], y = 30,
  // and x in [28..42] with the extension of 0.1 m at both ends.
  layer->setSemanticMap(make_single_door_map("map", -1.0 + 0.025, 0.525, -0.5 + 0.025, 0.525));

  double min_x = 1e30, min_y = 1e30, max_x = -1e30, max_y = -1e30;
  layer->updateBounds(0.0, 0.0, 0.0, &min_x, &min_y, &max_x, &max_y);

  auto * master = layered_costmap.getCostmap();
  layer->updateCosts(*master, 0, 0, 60, 60);

  for (unsigned int mx = 28; mx <= 42; ++mx) {
    EXPECT_EQ(master->getCost(mx, 30), nav2_costmap_2d::LETHAL_OBSTACLE);
  }
  EXPECT_EQ(master->getCost(27, 30), nav2_costmap_2d::FREE_SPACE);
  EXPECT_EQ(master->getCost(43, 30), nav2_costmap_2d::FREE_SPACE);
}

TEST_F(SemanticDoorLayerTest, MissingTransformHandledGracefully)
{
  auto node = std::make_shared<nav2::LifecycleNode>("test_semantic_door_layer_no_tf");
  node->declare_parameter("semantic_door_layer.transform_tolerance", 0.01);

  nav2_costmap_2d::LayeredCostmap layered_costmap("odom", true, false);
  layered_costmap.resizeMap(20, 20, 0.05, 0.0, 0.0);

  auto tf_buffer = std::make_shared<nav2::TransformBuffer>(node->get_clock());
  auto layer = std::make_shared<arips_nav2_costmap_plugins::SemanticDoorLayer>();
  layer->initialize(&layered_costmap, "semantic_door_layer", tf_buffer.get(), node, nullptr);
  layer->setSemanticMap(make_single_door_map("map", 0.1, 0.1, 0.5, 0.1));

  double min_x = 1e30, min_y = 1e30, max_x = -1e30, max_y = -1e30;
  EXPECT_NO_THROW(layer->updateBounds(0.0, 0.0, 0.0, &min_x, &min_y, &max_x, &max_y));

  auto * master = layered_costmap.getCostmap();
  EXPECT_NO_THROW(layer->updateCosts(*master, 0, 0, 20, 20));
  EXPECT_EQ(master->getCost(5, 2), nav2_costmap_2d::FREE_SPACE);
}
