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

TEST(SegmentQueue, TerminalPivotTakesShortestTurnAndHoldsPosition)
{
  Limits limits;
  limits.yaw = .004;
  const auto clear = [](Pose) {return false;};
  Pose start{0, 0, 3.};
  const Pose goal{-.015, .001, -3.};
  FittedTracker tracker({start, goal});
  ASSERT_TRUE(tracker.prepare(start, limits, .324, clear));
  ASSERT_TRUE(tracker.orienting());
  while (!tracker.done()) {
    const auto command = tracker.take();
    EXPECT_EQ(command.v, 0.);
    EXPECT_GT(command.w, 0.);
    start = predict(start, command, arc_time);
  }
  EXPECT_NEAR(angle(start.yaw - goal.yaw), 0., 1e-6);
  tracker.invalidate();  // A stale costmap brake must not lose the latch.
  const Pose shifted{goal.x, goal.y + .05, goal.yaw + .015};
  ASSERT_TRUE(tracker.prepare(shifted, limits, .324, clear));
  EXPECT_TRUE(tracker.done());
  EXPECT_TRUE(SegmentQueue{}.arrived(tracker, shifted, goal, limits));
  EXPECT_FALSE(tracker.atFinalApproach({goal.x, goal.y + .081, goal.yaw}, limits));
}

TEST(SegmentQueue, TerminalModeRespectsOrderedProgressAndObstacles)
{
  const Limits limits;
  FittedTracker reversal({{}, {.2, 0, 0}, {}});
  EXPECT_FALSE(reversal.atFinalApproach({}, limits));
  FittedTracker loop({{}, {.2, 0, 0}, {.2, .2, 1.57}, {0, .2, 3.14}, {0, 0, -1.57}});
  EXPECT_FALSE(loop.atFinalApproach({}, limits));
  FittedTracker pivot({{}, {.01, 0, 1.}});
  EXPECT_FALSE(pivot.prepare({}, limits, .324, [](Pose p) {return p.yaw > .5;}));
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
  EXPECT_DOUBLE_EQ(limits.goal_xy, .080);
  EXPECT_DOUBLE_EQ(limits.max_deviation, .15);
  const Pose goal{1., 0, 0}, residual{1., .080, 0};
  FittedTracker tracker(std::vector<Pose>{{}, goal});
  ASSERT_TRUE(tracker.prepare({}, limits, .324, [](Pose) {return false;}));
  SegmentQueue queue;
  EXPECT_FALSE(queue.arrived(tracker, residual, goal, limits));
  while (!tracker.done()) {tracker.take();}
  queue.arcs.push_back({1, {.03, 0}, tracker});
  EXPECT_FALSE(queue.arrived(tracker, residual, goal, limits));
  EXPECT_TRUE(tracker.atFinalApproach(residual, limits));
  EXPECT_FALSE(tracker.atFinalApproach({1., .09, 0}, limits));
  queue.arcs.clear();
  EXPECT_TRUE(queue.arrived(tracker, residual, goal, limits));
  EXPECT_FALSE(queue.arrived(tracker, {1., .0801, 0}, goal, limits));
  EXPECT_FALSE(queue.arrived(tracker, {1., .05, limits.goal_yaw + .001}, goal, limits));
}

TEST(SegmentQueue, ShiftedArrivalAvoidsTranslatingAgain)
{
  const auto clear = [](Pose) {return false;};
  Limits limits;
  limits.speed = .30;
  limits.goal_crawl_distance = .05;
  const Pose goal{1., 0, 0};
  FittedTracker tracker({{}, goal});
  ASSERT_TRUE(tracker.prepare({}, limits, .324, clear));
  while (!tracker.done()) {tracker.take();}
  const Pose settled{1., .074, .045};
  EXPECT_TRUE(SegmentQueue{}.arrived(tracker, settled, goal, limits));
  const Pose outside_yaw{1., .074, .060};
  EXPECT_FALSE(SegmentQueue{}.arrived(tracker, outside_yaw, goal, limits));
  tracker.invalidate();
  ASSERT_TRUE(tracker.prepare(outside_yaw, limits, .324, clear));
  ASSERT_TRUE(tracker.orienting());
  ASSERT_FALSE(tracker.done());
  while (!tracker.done()) {
    const auto v = tracker.take();
    EXPECT_EQ(v.v, 0.);
    EXPECT_LT(v.w, 0.);
    EXPECT_GE(v.w, -.300001);
  }
  // An intentional 74 mm drive from a new goal still translates.
  FittedTracker fresh({{}, {.074, 0, 0}});
  ASSERT_TRUE(fresh.prepare({}, limits, .324, clear));
  EXPECT_GT(fresh.take().v, 0.);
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
