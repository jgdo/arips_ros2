#include "../src/segment_queue.hpp"
#include <gtest/gtest.h>

namespace arips_controller
{
namespace
{
SegmentQueue straight(double speed)
{
  SegmentQueue q;
  for (int i = 1; i <= 3; ++i) {
    q.arcs.push_back({i, {speed, 0}, Tracker()});
  }
  return q;
}

TEST(SegmentQueue, RefillUsesRemainingFraction)
{
  auto q = straight(0.3);
  EXPECT_GT(q.remaining(), queue_time);
  q.arcs.front().start = 0.6;
  EXPECT_LT(q.remaining(), queue_time);
  EXPECT_NEAR(q.remaining(), .24, 1e-8);
}

TEST(SegmentQueue, ReplaceAtFirstEligibleBoundaryAndDrainIfLate)
{
  auto q = straight(.3);
  q.arcs.front().start = .6;
  auto cut = q.cut(.02, .4);
  ASSERT_TRUE(cut);
  EXPECT_EQ(cut->count, 2u);
  EXPECT_NEAR(cut->fraction, 1., 1e-8);
  EXPECT_NEAR(cut->distance, .042, 1e-8);
  EXPECT_EQ(q.cut(.05, .4)->count, 3u);
  EXPECT_FALSE(q.cut(.15, .4));
}

TEST(SegmentQueue, PauseRespectsProgressAgeAndBraking)
{
  auto q = straight(.3);
  q.arcs.front().start = .6;
  auto cut = q.cut(.02, .4, .3);
  ASSERT_TRUE(cut);
  EXPECT_EQ(cut->count, 2u);
  EXPECT_NEAR(cut->fraction, .8, 1e-8);
  EXPECT_NEAR(cut->distance, .036, 1e-8);
  EXPECT_FALSE(q.feasible(*cut, .3, .4, .07));
  EXPECT_FALSE(q.feasible(*cut, .3, .4, .07, .006));
  EXPECT_TRUE(q.feasible(*cut, .3, .4, .07, .03));
  auto slow = straight(.1);
  EXPECT_TRUE(slow.feasible(*slow.cut(0, .4, .1), .1, .4, .05));
}

TEST(SegmentQueue, ReversalRequiresBrakingBeforeHandoff)
{
  const auto q = straight(.3);
  const auto cut = *q.cut(0, .324);
  EXPECT_EQ(q.brakingCredit(cut, .324, {-.3, 0}), 0);
  EXPECT_EQ(q.brakingCredit(cut, .324, {0, 1}), 0);
  EXPECT_FALSE(q.feasible(cut, .3, .324, .05, q.brakingCredit(cut, .324, {.3, 1})));
  EXPECT_TRUE(q.feasible(cut, .3, .324, .05, q.brakingCredit(cut, .324, {.3, 0})));
}

TEST(SegmentQueue, PauseFromRestIncludesAcceleration)
{
  const auto q = straight(.3);
  const auto cut = q.cut(0, .4, 0.);
  ASSERT_TRUE(cut);
  EXPECT_EQ(cut->count, 1u);
  EXPECT_NEAR(cut->fraction, 1. / 3, 1e-8);
  EXPECT_NEAR(cut->distance, .01, 1e-8);
}

TEST(SegmentQueue, SweepIncludesInteriorAndClippedArc)
{
  auto q = straight(-.3);
  q.arcs.front().start = .5;
  q.arcs.back().end = .5;
  auto obstacle = [](Pose p) {return std::abs(p.x + .03) < .001;};
  Pose pose{};
  EXPECT_FALSE(q.sweep(pose, obstacle, 3));
  auto clear = [](Pose) {return false;};
  pose = {};
  EXPECT_TRUE(q.sweep(pose, clear, 3));
  EXPECT_NEAR(pose.x, -.06, 1e-8);
  EXPECT_NEAR(peak({-.3, 1}, .4), .5, 1e-8);
  EXPECT_NEAR(peak({0, -1}, .4), .2, 1e-8);
}
}  // namespace
}  // namespace arips_controller
