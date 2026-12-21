#include <gtest/gtest.h>
#include "../src/motion.hpp"

namespace arips_controller
{
TEST(Motion, DelayedPose)
{
  const auto dt = 1.55 - 1.2;
  EXPECT_NEAR(predict({}, {1, 0}, dt).x, 0.35, 1e-10);
  const auto arc = predict({}, {-1, 2}, dt);
  EXPECT_NEAR(arc.x, -std::sin(0.7) / 2, 1e-10);
  EXPECT_NEAR(arc.y, (std::cos(0.7) - 1) / 2, 1e-10);
  EXPECT_DOUBLE_EQ(predict({}, {0, -1}, dt).yaw, -dt);
}

TEST(Motion, BothLimitsPreserveCurvature)
{
  Limits limits;
  limits.speed = 1;
  for (int direction : {-1, 1}) {
    for (double k : {-20., -1., 0., 1., 20.}) {
      auto cmd = pursuit(k, direction, limits);
      EXPECT_GT(direction * cmd.v, 0);
      EXPECT_NEAR(cmd.w / cmd.v, k, 1e-10);
      EXPECT_LE(std::abs(cmd.v * cmd.w), limits.centrifugal + 1e-10);
      EXPECT_LE(std::abs(cmd.w), limits.rotation);
    }
  }
  EXPECT_DOUBLE_EQ(pursuit(1, 1, limits).v, std::sqrt(0.2));
}

TEST(Motion, Boundaries)
{
  std::vector<Pose> path{{0,0,0}, {0.2,0,0}, {0.2,0,0}, {0.1,0,0},
    {0.1,0,0.5}, {0.1,0,1.57}, {0.1,0.2,1.57}};
  ASSERT_EQ(split(path).size(), 4u);
  Tracker tracker(path);
  EXPECT_GT(tracker.step(path[0], {}).v, 0);
  EXPECT_EQ(tracker.step(path[1], {}).v, 0);
  EXPECT_LT(tracker.step(path[1], {}).v, 0);
  EXPECT_EQ(tracker.step(path[3], {}).v, 0);
  auto pivot = tracker.step(path[4], {});
  EXPECT_EQ(pivot.v, 0);
  EXPECT_GT(pivot.w, 0);
  EXPECT_EQ(tracker.step(path[5], {}).v, 0);
  EXPECT_GT(tracker.step(path[5], {}).v, 0);
  EXPECT_NEAR(angle(-3.14 - 3.14), 0.0031853, 1e-6);
}
}  // namespace arips_controller

TEST(Motion, ReportsActiveLimiter)
{
  using namespace arips_controller;
  Limits limits;
  EXPECT_STREQ(pursuit(0, 1, limits).limiter, "max_vel");
  limits.speed_source = "nav2_speed_limit";
  EXPECT_STREQ(pursuit(0, -1, limits).limiter, "nav2_speed_limit");
  limits.speed = 1;
  EXPECT_STREQ(pursuit(-1, -1, limits).limiter, "max_centrifugal_accel");
  EXPECT_STREQ(pursuit(20, 1, limits).limiter, "max_rot_vel");
  Tracker pivot({{0,0,0}, {0,0,1.57}});
  EXPECT_STREQ(pivot.step({}, limits).limiter, "rotate_in_place");
  EXPECT_STREQ(pivot.step({0,0,1.57}, limits).limiter, "segment_end");
}

namespace arips_controller
{
TEST(Motion, BrakingPreservesCurvatureAndStricterLimits)
{
  Limits limits;
  limits.speed = 0.3;
  EXPECT_NEAR(stoppingDistance(-0.2, limits), 0.04, 1e-10);
  for (int direction : {-1, 1}) {
    const auto cmd = pursuit(-2.0, direction, limits);
    const auto reduced = brake(cmd, 0.075, false, limits);
    EXPECT_NEAR(reduced.v, direction * 0.175, 1e-10);
    EXPECT_NEAR(reduced.w / reduced.v, -2.0, 1e-10);
    EXPECT_STREQ(reduced.limiter, "segment_braking");
    const auto tight = pursuit(40.0, direction, limits);
    EXPECT_DOUBLE_EQ(brake(tight, 0.02, true, limits).v, tight.v);
  }
  EXPECT_DOUBLE_EQ(brake({0.03, 0}, 0.02, true, limits).v, 0.03);
}

TEST(Motion, LinearRampFromMaximumToCrawl)
{
  Limits limits;
  limits.speed = 0.3;
  limits.deceleration = 0.1;
  limits.min_speed = 0.03;
  limits.goal_crawl_distance = 0.06;
  const auto cmd = pursuit(0, 1, limits);
  EXPECT_DOUBLE_EQ(brake(cmd, 0.51, true, limits).v, 0.3);
  EXPECT_NEAR(brake(cmd, 0.3975, true, limits).v, 0.2325, 1e-10);
  EXPECT_NEAR(brake(cmd, 0.285, true, limits).v, 0.165, 1e-10);
  EXPECT_NEAR(brake(cmd, 0.1725, true, limits).v, 0.0975, 1e-10);
  EXPECT_DOUBLE_EQ(brake(cmd, 0.06, true, limits).v, 0.03);
  EXPECT_DOUBLE_EQ(brake(cmd, 0.02, true, limits).v, 0.03);
  // A tighter steering cap wins until the distance ramp becomes more restrictive.
  const auto turn = pursuit(5, 1, limits);
  EXPECT_DOUBLE_EQ(brake(turn, 0.285, true, limits).v, turn.v);
  EXPECT_NEAR(brake(turn, 0.1725, true, limits).v, 0.0975, 1e-10);
}

TEST(Motion, IndependentCrawlDistancesAcrossReversalAndPivot)
{
  Limits limits;
  limits.speed = 0.3;
  limits.segment_end_crawl_distance = 0.06;
  limits.goal_crawl_distance = 0.03;
  Tracker tracker({{0,0,0}, {1,0,0}, {0,0,0}});
  auto intermediate = tracker.step({0.96,0,0}, limits);
  EXPECT_DOUBLE_EQ(intermediate.v, 0.05);
  EXPECT_STREQ(intermediate.limiter, "segment_end_crawl");
  EXPECT_DOUBLE_EQ(tracker.step({1,0,0}, limits).v, 0);
  EXPECT_NEAR(tracker.step({0.075,0,0}, limits).v, -0.175, 1e-10);
  auto crawl = tracker.step({0.025,0,0}, limits);
  EXPECT_DOUBLE_EQ(crawl.v, -0.05);
  EXPECT_STREQ(crawl.limiter, "goal_crawl");
  EXPECT_DOUBLE_EQ(tracker.step({0.01,0,0}, limits).v, 0);
  Tracker pivot({{0,0,0}, {0.04,0,0}, {0.04,0,1.57}});
  EXPECT_STREQ(pivot.step({}, limits).limiter, "segment_end_crawl");
  limits.segment_end_crawl_distance = 0;
  EXPECT_NEAR(pivot.step({}, limits).v, 0.05 + 0.25 * 0.04 / 0.09, 1e-10);
}

TEST(Motion, BrakingUsesRemainingPolylineAndRolloutRecomputes)
{
  Tracker bent({{0,0,0}, {0.05,0,0}, {0.05,0.2,1.57}});
  bent.step({0.02,0,0}, {});
  EXPECT_NEAR(bent.remaining(), 0.23, 1e-10);
  Tracker tracker({{0,0,0}, {0.06,0,0}});
  auto result = Rollout{}.select(tracker, {}, {}, [](Pose) {return false;});
  ASSERT_TRUE(result.velocity);
  EXPECT_DOUBLE_EQ(result.velocity->v, 0.1);
  EXPECT_DOUBLE_EQ(result.segment_remaining, 0.06);
  bool saw_crawl = false;
  double previous = 0.1;
  for (size_t i = 1; i < result.trajectory.size(); ++i) {
    double speed = (result.trajectory[i].x - result.trajectory[i - 1].x) / 0.05;
    EXPECT_LE(speed, previous + 1e-10);
    saw_crawl |= std::abs(speed - 0.05) < 1e-10;
    previous = speed;
  }
  EXPECT_TRUE(saw_crawl);
  EXPECT_DOUBLE_EQ(previous, 0);
}
}  // namespace arips_controller
