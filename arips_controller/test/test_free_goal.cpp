#include <gtest/gtest.h>
#include "../src/free_goal.hpp"

using namespace arips_controller;

TEST(FreeGoal, NearestFirstWithTheSameHeading)
{
  const Pose goal{1, 2, .7};
  // A wall leaves everything from x = 0.965 downwards free.
  const auto poses = freeGoals(goal, .1, [](Pose p) {return p.x > .965;});
  ASSERT_FALSE(poses.empty());
  EXPECT_NEAR(poses.front().x, .96, 1e-9);
  EXPECT_NEAR(poses.front().y, 2, 1e-9);
  double last = 0;
  for (const auto & p : poses) {
    const double d = std::hypot(p.x - goal.x, p.y - goal.y);
    EXPECT_GE(d, last - 1e-9);
    EXPECT_LE(d, .1 + 1e-9);
    EXPECT_LE(p.x, .965);
    EXPECT_DOUBLE_EQ(p.yaw, goal.yaw);
    last = d;
  }
}

TEST(FreeGoal, NothingFreeOrDisabled)
{
  EXPECT_TRUE(freeGoals({}, .1, [](Pose) {return true;}).empty());
  EXPECT_TRUE(freeGoals({}, 0, [](Pose) {return false;}).empty());
  // Free space just outside the reach does not count.
  EXPECT_TRUE(freeGoals({}, .1, [](Pose p) {return p.x < .105;}).empty());
}
