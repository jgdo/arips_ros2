#include <chrono>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "arips_nav2_costmap_plugins/map_clearing_obstacle_layer.hpp"
#include "arips_nav2_costmap_plugins/semantic_door_layer.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_costmap_2d/layered_costmap.hpp"
#include "nav2_ros_common/lifecycle_node.hpp"
#include "pluginlib/class_loader.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"

using nav2_costmap_2d::FREE_SPACE;
using nav2_costmap_2d::LETHAL_OBSTACLE;

namespace
{
// Stands in for the static layer: always marks the same world positions.
class FakeMap : public nav2_costmap_2d::Layer
{
public:
  std::vector<std::pair<double, double>> points;

  void reset() override {}
  bool isClearable() override {return false;}
  void updateBounds(
    double, double, double, double * min_x, double * min_y, double * max_x,
    double * max_y) override
  {
    if (!whole_map) {return;}
    *min_x = *min_y = -100;
    *max_x = *max_y = 100;
  }
  void updateCosts(nav2_costmap_2d::Costmap2D & master, int x0, int y0, int xn, int yn) override
  {
    for (const auto & [x, y] : points) {
      unsigned int mx, my;
      if (master.worldToMap(x, y, mx, my) && int(mx) >= x0 && int(mx) < xn && int(my) >= y0 &&
        int(my) < yn)
      {
        master.setCost(mx, my, LETHAL_OBSTACLE);
      }
    }
  }
  bool whole_map = true;
};

class MapClearing : public ::testing::Test
{
protected:
  static void SetUpTestSuite() {rclcpp::init(0, nullptr);}
  static void TearDownTestSuite() {rclcpp::shutdown();}

  void create(bool rolling = false, double cleared_time = 60.0, double merge_distance = 0.0)
  {
    node = std::make_shared<nav2::LifecycleNode>("test_map_clearing");
    node->declare_parameter("obstacle_layer.cleared_time", cleared_time);
    node->declare_parameter("obstacle_layer.merge_distance", merge_distance);
    node->declare_parameter("obstacle_layer.footprint_clearing_enabled", false);
    costmap = std::make_unique<nav2_costmap_2d::LayeredCostmap>("map", rolling, false);
    tf = std::make_shared<nav2::TransformBuffer>(node->get_clock());
    map = std::make_shared<FakeMap>();
    layer = std::make_shared<arips_nav2_costmap_plugins::MapClearingObstacleLayer>();
    doors = std::make_shared<arips_nav2_costmap_plugins::SemanticDoorLayer>();
    costmap->addPlugin(map);
    costmap->addPlugin(layer);
    costmap->addPlugin(doors);
    layer->initialize(costmap.get(), "obstacle_layer", tf.get(), node, nullptr);
    doors->initialize(costmap.get(), "semantic_door_layer", tf.get(), node, nullptr);
    costmap->resizeMap(80, 80, 0.05, 0.0, 0.0);
  }

  // One sensor at (0.525, 2.025) hits these points.
  void look(const std::vector<std::pair<double, double>> & hits)
  {
    layer->clearStaticObservations(true, true);
    sensor_msgs::msg::PointCloud2 cloud;
    sensor_msgs::PointCloud2Modifier modifier(cloud);
    modifier.setPointCloud2FieldsByString(1, "xyz");
    modifier.resize(hits.size());
    sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"), z(cloud, "z");
    for (const auto & [hx, hy] : hits) {
      *x = hx;
      *y = hy;
      *z = 0.2;
      ++x; ++y; ++z;
    }
    geometry_msgs::msg::Point origin;
    origin.x = 0.525;
    origin.y = 2.025;
    layer->addStaticObservation(
      nav2_costmap_2d::Observation(origin, cloud, 10.0, 0.0, 10.0, 0.0), true, true);
  }

  void update(int n = 1, double x = 0.5, double y = 2.0)
  {
    for (int i = 0; i < n; ++i) {costmap->updateMap(x, y, 0.0);}
  }

  int cost(double x, double y)
  {
    unsigned int mx, my;
    EXPECT_TRUE(costmap->getCostmap()->worldToMap(x, y, mx, my));
    return costmap->getCostmap()->getCost(mx, my);
  }

  nav2::LifecycleNode::SharedPtr node;
  std::shared_ptr<nav2::TransformBuffer> tf;
  std::unique_ptr<nav2_costmap_2d::LayeredCostmap> costmap;
  std::shared_ptr<FakeMap> map;
  std::shared_ptr<arips_nav2_costmap_plugins::MapClearingObstacleLayer> layer;
  std::shared_ptr<arips_nav2_costmap_plugins::SemanticDoorLayer> doors;
};
}  // namespace

TEST_F(MapClearing, PluginlibLoadsLayer)
{
  pluginlib::ClassLoader<nav2_costmap_2d::Layer> loader(
    "nav2_costmap_2d", "nav2_costmap_2d::Layer");
  EXPECT_NE(
    loader.createSharedInstance("arips_nav2_costmap_plugins::MapClearingObstacleLayer"), nullptr);
}

TEST_F(MapClearing, ClearsAfterEnoughViewsOnlyWhereSeen)
{
  create();
  map->points = {{1.525, 2.025}, {1.525, 3.025}};
  look({{3.025, 2.025}});
  update(2);
  EXPECT_EQ(cost(1.525, 2.025), LETHAL_OBSTACLE) << "cleared after too few views";
  update();
  EXPECT_EQ(cost(1.525, 2.025), FREE_SPACE);
  EXPECT_EQ(cost(1.525, 3.025), LETHAL_OBSTACLE) << "never seen";
  EXPECT_EQ(cost(3.025, 2.025), LETHAL_OBSTACLE) << "sensor obstacle";
}

TEST_F(MapClearing, ClearsGapsBetweenBeams)
{
  create();
  costmap->resizeMap(400, 400, 0.01, 0.0, 0.0);
  // These beams are 3 cm apart at x = 1.525.
  look({{3.025, 2.025}, {3.025, 2.1}});
  map->points = {{1.525, 2.035}, {1.525, 2.045}, {1.525, 2.085}};
  update(3);
  EXPECT_EQ(cost(1.525, 2.035), FREE_SPACE);
  EXPECT_EQ(cost(1.525, 2.045), FREE_SPACE);
  EXPECT_EQ(cost(1.525, 2.085), LETHAL_OBSTACLE) << "beside the beams";
}

TEST_F(MapClearing, KeepsMapNearSensorObstacles)
{
  create();
  map->points = {{2.925, 2.025}, {2.875, 2.025}};
  look({{3.025, 2.025}});
  update(5);
  EXPECT_EQ(cost(2.925, 2.025), LETHAL_OBSTACLE) << "10 cm in front of a hit";
  EXPECT_EQ(cost(2.875, 2.025), FREE_SPACE) << "15 cm in front of a hit";
}

TEST_F(MapClearing, MergesSensorObstaclesWithMapWalls)
{
  create(false, 60.0, 0.05);
  map->points = {{3.075, 2.025}, {2.025, 1.025}};
  look({{3.025, 2.025}, {2.925, 2.525}});
  update(5);
  EXPECT_NE(cost(3.025, 2.025), LETHAL_OBSTACLE) << "one cell in front of a wall";
  EXPECT_EQ(cost(3.075, 2.025), LETHAL_OBSTACLE) << "the wall itself";
  EXPECT_EQ(cost(2.925, 2.525), LETHAL_OBSTACLE) << "away from walls";
  // Without the wall, the same hit is an obstacle.
  map->points = {};
  update();
  EXPECT_EQ(cost(3.025, 2.025), LETHAL_OBSTACLE);
}

TEST_F(MapClearing, HitBringsObstacleBackAndRestartsCounting)
{
  create();
  map->points = {{1.525, 2.025}};
  look({{3.025, 2.025}});
  update(3);
  ASSERT_EQ(cost(1.525, 2.025), FREE_SPACE);
  look({{1.525, 2.025}});
  update();
  EXPECT_EQ(cost(1.525, 2.025), LETHAL_OBSTACLE);
  look({{3.025, 2.025}});
  update(2);
  EXPECT_EQ(cost(1.525, 2.025), LETHAL_OBSTACLE);
  update();
  EXPECT_EQ(cost(1.525, 2.025), FREE_SPACE);
}

TEST_F(MapClearing, ReturnsAfterTimeoutWithoutAMapUpdate)
{
  create(false, 0.3);
  map->points = {{1.525, 2.025}};
  look({{3.025, 2.025}});
  update(3);
  look({{0.525, 3.025}});
  map->whole_map = false;
  update();
  EXPECT_EQ(cost(1.525, 2.025), FREE_SPACE) << "still remembered";
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  update();
  EXPECT_EQ(cost(1.525, 2.025), LETHAL_OBSTACLE);
}

TEST_F(MapClearing, ResetForgetsObstaclesOnly)
{
  create();
  map->points = {{1.525, 2.025}};
  look({{3.025, 2.025}});
  update(3);
  EXPECT_EQ(cost(3.025, 2.025), LETHAL_OBSTACLE);
  look({{0.525, 3.025}});
  layer->reset();
  update();
  EXPECT_NE(cost(1.525, 2.025), LETHAL_OBSTACLE);
  EXPECT_NE(cost(3.025, 2.025), LETHAL_OBSTACLE);
}

TEST_F(MapClearing, DoorStaysAlthoughSeenThrough)
{
  create();
  map->points = {{1.525, 2.025}};
  auto msg = std::make_shared<arips_semantic_map_msgs::msg::SemanticMap>();
  msg->header.frame_id = "map";
  msg->doors.resize(1);
  msg->doors[0].pivot.x = msg->doors[0].extent.x = 1.525;
  msg->doors[0].pivot.y = 1.525;
  msg->doors[0].extent.y = 2.525;
  doors->setSemanticMap(msg);
  look({{3.025, 2.025}});
  update(10);
  for (double y = 1.525; y < 2.54; y += 0.05) {
    EXPECT_EQ(cost(1.525, y), LETHAL_OBSTACLE) << y;
  }
}

TEST_F(MapClearing, MovingWindowKeepsPlaces)
{
  create(true);
  map->points = {{1.525, 2.025}, {1.825, 2.325}, {1.225, 1.725}, {-0.625, -0.425}};
  update();
  look({{2.225, 2.025}});
  update(3);
  look({});
  // Move by whole and broken cells, also to negative origins.
  for (const auto & [x, y] : std::vector<std::pair<double, double>>{
      {0.8, 2.3}, {0.21, 1.33}, {0.5, 1.07}, {0.5, 2.0}})
  {
    update(1, x, y);
    EXPECT_EQ(cost(1.525, 2.025), FREE_SPACE) << x;
    EXPECT_EQ(cost(1.825, 2.325), LETHAL_OBSTACLE) << x;
    EXPECT_EQ(cost(1.225, 1.725), LETHAL_OBSTACLE) << x;
  }
}
