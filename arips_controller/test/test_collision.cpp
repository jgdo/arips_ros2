#include <gtest/gtest.h>
#include "../src/collision.hpp"

namespace arips_controller
{
using namespace nav2_costmap_2d;

TEST(Collision, PaddedPolygonInteriorAndFrame)
{
  Costmap2D map(100, 100, 0.02, -1, -1);
  std::vector<geometry_msgs::msg::Point> footprint(4);
  footprint[0].x = footprint[3].x = -0.3;
  footprint[1].x = footprint[2].x = 0.1;
  footprint[0].y = footprint[1].y = -0.1;
  footprint[2].y = footprint[3].y = 0.1;
  FootprintCheck blocked(map, footprint, {0.4, 0, std::numbers::pi / 2});
  EXPECT_FALSE(blocked({}));
  map.setCost(70, 54, 18);
  EXPECT_FALSE(blocked.aboveThreshold({}, 0));
  EXPECT_TRUE(blocked.aboveThreshold({0.09, -0.01, 0}, 17));
  EXPECT_FALSE(blocked.aboveThreshold({0.09, -0.01, 0}, 18));
  map.setCost(70, 42, LETHAL_OBSTACLE);
  EXPECT_TRUE(blocked({}));
  ASSERT_EQ(blocked.contacts.size(), 1u);
  const auto & hit = blocked.contacts.front();
  EXPECT_EQ(hit.outline.size(), footprint.size());
  ASSERT_FALSE(hit.lethal.empty());
  EXPECT_NEAR(hit.lethal.front().x, 0.41, 1e-10);
  EXPECT_NEAR(hit.lethal.front().y, -0.15, 1e-10);
  EXPECT_TRUE(hit.unknown.empty());
  EXPECT_FALSE(blocked({0, 0, std::numbers::pi}));
  map.setCost(70, 42, NO_INFORMATION);
  EXPECT_TRUE(blocked({}));
  ASSERT_EQ(blocked.contacts.size(), 2u);
  EXPECT_FALSE(blocked.contacts.back().unknown.empty());
  EXPECT_TRUE(blocked.contacts.back().lethal.empty());
  map.setCost(70, 42, INSCRIBED_INFLATED_OBSTACLE);
  EXPECT_FALSE(blocked({}));
  EXPECT_TRUE(blocked({2, 0, 0}));
  ASSERT_EQ(blocked.contacts.size(), 3u);
  EXPECT_FALSE(blocked.contacts.back().outline.empty());
  EXPECT_TRUE(blocked.contacts.back().lethal.empty());
  EXPECT_TRUE(blocked.contacts.back().unknown.empty());
}

TEST(Collision, NearestObstacle)
{
  Costmap2D map(100, 100, 0.02, -1, -1);
  const std::vector<geometry_msgs::msg::Point> footprint;
  FootprintCheck check(map, footprint, {0.4, 0, std::numbers::pi / 2});
  map.setCost(70, 55, NO_INFORMATION);
  map.setCost(70, 56, INSCRIBED_INFLATED_OBSTACLE);
  EXPECT_TRUE(std::isinf(check.nearestObstacle({}, 0.4)));
  map.setCost(70, 67, LETHAL_OBSTACLE);  // 0.35 m ahead, 0.01 m aside.
  EXPECT_NEAR(check.nearestObstacle({}, 0.4), std::hypot(0.35, 0.01), 1e-9);
  EXPECT_NEAR(check.nearestObstacle({0.1, 0, 2}, 0.4), std::hypot(0.25, 0.01), 1e-9);
  EXPECT_TRUE(std::isinf(check.nearestObstacle({}, 0.3)));
  // Partly and completely outside the map.
  EXPECT_TRUE(std::isinf(check.nearestObstacle({0, 1.4, 0}, 0.4)));
  EXPECT_TRUE(std::isinf(check.nearestObstacle({9, 9, 0}, 0.4)));
}

TEST(Collision, FutureCostChangesCommandAndKeepsRetryBudget)
{
  Tracker tracker({{0,0,0}, {0.1,0,0}, {0.1,0.4,1.57}});
  Rollout rollout;
  auto near = [](Pose p) {return p.x > 0.06;};
  auto clear = [](Pose) {return false;};
  auto close = rollout.select(tracker, {}, {}, clear, near);
  ASSERT_TRUE(close.velocity);
  EXPECT_TRUE(close.proximity);
  EXPECT_TRUE(close.close_lookahead_active);
  EXPECT_DOUBLE_EQ(close.lookahead, 0.1);
  ASSERT_EQ(close.targets.size(), 1u);
  EXPECT_DOUBLE_EQ(close.targets.front().x, 0.1);
  EXPECT_DOUBLE_EQ(close.velocity->w, 0);
  ASSERT_EQ(close.trajectory.size(), 31u);
  EXPECT_NEAR(close.trajectory[1].x, 0.005, 1e-10);
  EXPECT_DOUBLE_EQ(close.trajectory[1].y, 0);
  EXPECT_GT(close.trajectory.back().y, 0);  // Later commands turn into the corner.
  auto normal = rollout.select(tracker, {}, {}, clear);
  ASSERT_TRUE(normal.velocity);
  EXPECT_FALSE(normal.proximity);
  EXPECT_FALSE(normal.close_lookahead_active);
  EXPECT_DOUBLE_EQ(normal.lookahead, 0.3);
  EXPECT_GT(normal.velocity->w, 0);
  auto blocked = rollout.select(tracker, {}, {}, [](Pose p) {return p.x > 0.08;}, near);
  EXPECT_FALSE(blocked.velocity);
  ASSERT_EQ(blocked.targets.size(), 3u);
  EXPECT_DOUBLE_EQ(blocked.targets[0].x, 0.1);
  EXPECT_DOUBLE_EQ(blocked.targets[1].x, 0.05);
  EXPECT_DOUBLE_EQ(blocked.targets[2].x, 0.025);
}

TEST(Collision, TwoHalvingsAndNoProgressOnFailure)
{
  Tracker tracker({{0,0,0}, {0.1,0,0}, {0.1,0.4,1.57}});
  // Only the shortest target is before the corner and starts out straight.
  auto collision = [](Pose p) {return p.y > 1e-8;};
  auto failed = Rollout{0.05, 0.05, 1}.select(tracker, {}, {}, collision);
  EXPECT_FALSE(failed.velocity);
  ASSERT_EQ(failed.targets.size(), 2u);
  ASSERT_EQ(failed.trajectory.size(), 2u);
  EXPECT_TRUE(collision(failed.trajectory.back()));
  EXPECT_NEAR(failed.targets[0].y, 0.20, 1e-10);
  EXPECT_NEAR(failed.targets[1].y, 0.05, 1e-10);
  auto result = Rollout{0.05, 0.05, 2}.select(tracker, {}, {}, collision);
  ASSERT_TRUE(result.velocity);
  ASSERT_EQ(result.targets.size(), 3u);
  EXPECT_NEAR(result.targets[0].y, 0.20, 1e-10);
  EXPECT_NEAR(result.targets[1].y, 0.05, 1e-10);
  EXPECT_DOUBLE_EQ(result.targets[2].x, 0.075);
  ASSERT_EQ(result.trajectory.size(), 2u);
  EXPECT_DOUBLE_EQ(result.trajectory.front().x, 0);
  EXPECT_DOUBLE_EQ(result.trajectory.back().y, 0);
  EXPECT_EQ(result.velocity->w, 0);
  EXPECT_GT(result.velocity->v, 0);
}

TEST(Collision, RecomputesAcrossPivotAndDoesNotCommitFuture)
{
  Tracker tracker({{0,0,0}, {0.04,0,0}, {0.04,0,1.57}});
  Rollout rollout;
  EXPECT_FALSE(rollout.select(tracker, {}, {}, [](Pose p) {return p.yaw > 0.3;}).velocity);
  int samples = 0;
  auto result = rollout.select(tracker, {}, {}, [&](Pose) {++samples; return false;});
  ASSERT_TRUE(result.velocity);
  EXPECT_EQ(samples, 31);
  EXPECT_EQ(result.targets.size(), 1u);
  EXPECT_GT(result.velocity->v, 0);
  EXPECT_GT(tracker.step({}, {}).v, 0);
}

TEST(Collision, ReversePartialTickAndHeadingWrap)
{
  Tracker tracker({{0,0,3.1}, {0.6,0,-3.1}});
  Rollout rollout{0.125, 0.05, 0};
  std::vector<Pose> poses;
  auto result = rollout.select(tracker, {0,0,std::numbers::pi}, {}, [&](Pose p) {
      poses.push_back(p);
      return false;
    });
  ASSERT_TRUE(result.velocity);
  EXPECT_LT(result.velocity->v, 0);
  ASSERT_EQ(result.targets.size(), 1u);
  EXPECT_NEAR(std::abs(result.targets.front().yaw), std::numbers::pi, 1e-10);
  ASSERT_EQ(poses.size(), 4u);
  ASSERT_EQ(result.trajectory.size(), poses.size());
  EXPECT_DOUBLE_EQ(result.trajectory.back().x, poses.back().x);
  EXPECT_NEAR(poses.back().x, 0.0125, 1e-10);
}
}  // namespace arips_controller
