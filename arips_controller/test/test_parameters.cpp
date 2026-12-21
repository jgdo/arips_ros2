#include <gtest/gtest.h>
#include "../src/parameters.hpp"

namespace arips_controller
{
using rclcpp::Parameter;

TEST(Parameters, ValidateThenCommit)
{
  Parameters params("FollowPath");
  const std::vector<Parameter> changes{
    Parameter("FollowPath.lookahead_dist", 0.21), Parameter("FollowPath.max_vel", 0.25),
    Parameter("FollowPath.enable_diagnostics", true), Parameter("controller_frequency", 25.0),
    Parameter("Other.max_vel", 0.02)};
  EXPECT_TRUE(params.update(changes, false).empty());
  EXPECT_DOUBLE_EQ(params.snapshot().limits.speed, 0.1);
  ASSERT_TRUE(params.update(changes, true).empty());
  auto settings = params.snapshot();
  EXPECT_DOUBLE_EQ(settings.limits.lookahead, 0.21);
  EXPECT_DOUBLE_EQ(settings.limits.speed, 0.25);
  EXPECT_DOUBLE_EQ(settings.rollout.period, 0.04);
  EXPECT_TRUE(settings.diagnostics);
  for (const auto & bad : {
      Parameter("FollowPath.lookahead_dist", 0.0), Parameter("FollowPath.control_latency", -0.1),
      Parameter("FollowPath.max_rot_vel", std::numeric_limits<double>::infinity()),
      Parameter("FollowPath.lookahead_collision_halfing", -1),
      Parameter("FollowPath.close_obstacle_cost_threshold", 256),
      Parameter("FollowPath.max_vel", true)})
  {
    EXPECT_FALSE(params.update({Parameter("FollowPath.max_vel", 0.8), bad}, true).empty());
    EXPECT_DOUBLE_EQ(params.snapshot().limits.speed, 0.25);
  }
}

TEST(Parameters, ExternalLimitFollowsNewMaximum)
{
  Parameters params("Drive");
  params.setSpeedLimit(50, true);
  EXPECT_DOUBLE_EQ(params.snapshot().limits.speed, 0.05);
  ASSERT_TRUE(params.update({Parameter("Drive.max_vel", 0.3)}, true).empty());
  EXPECT_DOUBLE_EQ(params.snapshot().limits.speed, 0.15);
  params.setSpeedLimit(0.08, false);
  ASSERT_TRUE(params.update({Parameter("Drive.max_vel", 0.4)}, true).empty());
  EXPECT_DOUBLE_EQ(params.snapshot().limits.speed, 0.08);
  EXPECT_STREQ(params.snapshot().limits.speed_source, "nav2_speed_limit");
  params.setSpeedLimit(0, false);
  EXPECT_DOUBLE_EQ(params.snapshot().limits.speed, 0.4);
  EXPECT_STREQ(params.snapshot().limits.speed_source, "max_vel");
}
}  // namespace arips_controller

TEST(Parameters, LiveBrakingParameters)
{
  arips_controller::Parameters params("FollowPath");
  using rclcpp::Parameter;
  ASSERT_TRUE(params.update({Parameter("FollowPath.lin_decelleration", 0.3),
    Parameter("FollowPath.segment_end_crawl_distance", 0.07),
    Parameter("FollowPath.goal_crawl_distance", 0.0), Parameter("FollowPath.min_vel", 0.04)}, true).empty());
  auto limits = params.snapshot().limits;
  EXPECT_DOUBLE_EQ(limits.deceleration, 0.3);
  EXPECT_DOUBLE_EQ(limits.min_speed, 0.04);
  EXPECT_DOUBLE_EQ(limits.goal_crawl_distance, 0.0);
  EXPECT_DOUBLE_EQ(limits.segment_end_crawl_distance, 0.07);
  EXPECT_FALSE(params.update({Parameter("FollowPath.segment_end_crawl_distance", -0.1)}, true).empty());
  EXPECT_TRUE(params.update({Parameter("FollowPath.segment_end_crawl_distance", 0.0)}, true).empty());
  EXPECT_FALSE(params.update({Parameter("FollowPath.lin_decelleration", 0.0)}, true).empty());
  EXPECT_FALSE(params.update({Parameter("FollowPath.goal_crawl_distance", -0.1)}, true).empty());
}
