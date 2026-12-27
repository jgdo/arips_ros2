#include "../src/segment_queue.hpp"
#include <gtest/gtest.h>

namespace arips_controller
{
namespace
{
SegmentQueue straight(double speed, int count = 3)
{
  SegmentQueue q;
  for (int i = 1; i <= count; ++i) {
    q.arcs.push_back({i, {speed, 0}, FittedTracker()});
  }
  return q;
}

TEST(SegmentQueue, RefillUsesRemainingFraction)
{
  auto q = straight(0.3, 10);
  EXPECT_NEAR(q.remaining(), 1.0, 1e-8);
  q.arcs.front().start = 0.6;
  EXPECT_NEAR(q.remaining(), .94, 1e-8);
}

TEST(SegmentQueue, ReplaceAtFirstEligibleBoundaryAndDrainIfLate)
{
  auto q = straight(.3);
  q.arcs.front().start = .6;
  auto cut = q.cut(.02, .4, .1);
  ASSERT_TRUE(cut);
  EXPECT_EQ(cut->count, 2u);
  EXPECT_NEAR(cut->fraction, 1., 1e-8);
  EXPECT_NEAR(cut->distance, .042, 1e-8);
  EXPECT_EQ(q.cut(.05, .4, .1)->count, 3u);
  EXPECT_FALSE(q.cut(.15, .4, .1));
  cut = q.cut(.02, .4, .19);
  ASSERT_TRUE(cut);
  EXPECT_EQ(cut->count, 3u);
}

TEST(SegmentQueue, RecoveryReservesLatencyAndBraking)
{
  auto q = straight(.3, 10);
  q.arcs.front().start = .6;
  auto cut = q.recoveryCut(.02, .324, .1, .3, .05);
  ASSERT_TRUE(cut);
  EXPECT_EQ(cut->count, 3u);
  EXPECT_NEAR(cut->distance, .072, 1e-8);
  EXPECT_TRUE(q.feasible(*cut, .3, .324, .07));
  q.arcs.resize(3);
  EXPECT_FALSE(q.recoveryCut(.02, .324, .1, .3, .05));
}

TEST(SegmentQueue, GoalToleranceOnlyAfterRetirement)
{
  const Limits limits;
  EXPECT_DOUBLE_EQ(limits.goal_xy, .065);
  EXPECT_DOUBLE_EQ(limits.max_deviation, .15);
  const Pose goal{1., 0, 0}, residual{1., .065, 0};
  FittedTracker tracker(std::vector<Pose>{{}, goal});
  ASSERT_TRUE(tracker.prepare({}, limits, .324, [](Pose) {return false;}));
  SegmentQueue queue;
  EXPECT_FALSE(queue.arrived(tracker, residual, goal, limits));
  while (!tracker.done()) {tracker.take();}
  queue.arcs.push_back({1, {.03, 0}, tracker});
  EXPECT_FALSE(queue.arrived(tracker, residual, goal, limits));
  EXPECT_TRUE(queue.finishApproach(residual, goal, limits));
  EXPECT_FALSE(queue.finishApproach({1., .07, 0}, goal, limits));
  queue.arcs.clear();
  EXPECT_TRUE(queue.arrived(tracker, residual, goal, limits));
  EXPECT_FALSE(queue.arrived(tracker, {1., .0651, 0}, goal, limits));
  EXPECT_FALSE(queue.arrived(tracker, {1., .05, limits.yaw + .001}, goal, limits));
}

TEST(SegmentQueue, PauseRespectsProgressAgeAndBraking)
{
  auto q = straight(.3);
  q.arcs.front().start = .6;
  auto cut = q.cut(.02, .4, .1, .3);
  ASSERT_TRUE(cut);
  EXPECT_EQ(cut->count, 2u);
  EXPECT_NEAR(cut->fraction, .8, 1e-8);
  EXPECT_NEAR(cut->distance, .036, 1e-8);
  EXPECT_FALSE(q.feasible(*cut, .3, .4, .07));
  EXPECT_FALSE(q.feasible(*cut, .3, .4, .07, .006));
  EXPECT_TRUE(q.feasible(*cut, .3, .4, .07, .03));
  auto slow = straight(.1);
  EXPECT_TRUE(slow.feasible(*slow.cut(0, .4, .1, .1), .1, .4, .05));
  cut = q.cut(.02, .4, .19, .3);
  ASSERT_TRUE(cut);
  EXPECT_EQ(cut->count, 3u);
  EXPECT_NEAR(cut->fraction, .7, 1e-8);
}

TEST(SegmentQueue, ReversalRequiresBrakingBeforeHandoff)
{
  const auto q = straight(.3);
  const auto cut = *q.cut(0, .324, .1);
  EXPECT_EQ(q.brakingCredit(cut, .324, {-.3, 0}), 0);
  EXPECT_EQ(q.brakingCredit(cut, .324, {0, 1}), 0);
  EXPECT_FALSE(q.feasible(cut, .3, .324, .05, q.brakingCredit(cut, .324, {.3, 1})));
  EXPECT_TRUE(q.feasible(cut, .3, .324, .05, q.brakingCredit(cut, .324, {.3, 0})));
}

TEST(SegmentQueue, PauseFromRestIncludesAcceleration)
{
  const auto q = straight(.3);
  const auto cut = q.cut(0, .4, .1, 0.);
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
