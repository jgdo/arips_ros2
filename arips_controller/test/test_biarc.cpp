#include "../src/fitted_tracker.hpp"
#include <gtest/gtest.h>

namespace arips_controller
{
namespace
{
bool clear(Pose) {return false;}
void checkPose(Pose p, Pose target)
{
  EXPECT_LT(fit::distance(p, target), 1e-6);
  EXPECT_NEAR(angle(p.yaw - target.yaw), 0, 1e-6);
}

TEST(Biarc, AsymmetricJoinFitsPerpendicularGoal)
{
  std::vector<Pose> path{{}, {1, 0, 0}, {1, 0, fit::pi / 2}};
  double error = 0;
  EXPECT_FALSE(fit::follows(fit::biarc({}, path.back(), 1, 1), {}, path, 0, 2, error));
  auto curve = fit::Fitter(path, 1, .324, clear).fit({});
  ASSERT_TRUE(curve);
  ASSERT_GE(curve->size(), 2u);
  Pose p{};
  for (auto part : *curve) {
    EXPECT_GT(part.travel, 0);
    for (int j = 0; j <= 1000; ++j) {
      auto q = part.at(p, j * .001);
      EXPECT_LE(std::hypot(q.y, q.x - std::clamp(q.x, 0., 1.)), .010);
    }
    p = part.at(p);
  }
  checkPose(p, path.back());
}

TEST(Biarc, ReverseAndForwardDubinsTangents)
{
  for (int d : {-1, 1}) {
    Pose target{.3 * d, .1 * d, 0};
    auto parts = fit::dubins({}, target, d, .05, -.05);
    ASSERT_EQ(parts.size(), 3u);
    Pose p{};
    for (auto part : parts) {
      EXPECT_GT(d * part.travel, 0);
      p = part.at(p);
    }
    checkPose(p, target);
  }
}

TEST(Biarc, SubdivisionAndSweptPivot)
{
  std::vector<Pose> path{{}, {.2, 0, 0}, {.2, 0, fit::pi / 2}, {.2, .2, fit::pi / 2}};
  auto curve = fit::Fitter(path, 1, .324, clear).fit({});
  ASSERT_TRUE(curve);
  EXPECT_GE(curve->size(), 3u);
  Pose p{};
  for (auto part : *curve) {
    p = part.at(p);
                                           }
  checkPose(p, path.back());
  auto obstacle = [](Pose q) {return q.yaw > .4 && q.yaw < .6;};
  EXPECT_FALSE(fit::Fitter(path, 1, .324, obstacle).fit({}));
  EXPECT_FALSE(fit::Fitter(path, 1, .324, clear).fit({0, .011, 0}));
}

TEST(Biarc, FloatCommandsAndIndependentPreview)
{
  Limits limits;
  limits.speed = .3;
  const Pose goal{-.32, .02, -.1};
  FittedTracker tracker({{}, goal});
  ASSERT_TRUE(tracker.prepare({}, limits, .324, clear));
  auto preview = tracker;
  Pose p{};
  while (!tracker.done()) {
    const auto v = tracker.take();
    EXPECT_LT(v.v, 0);
    EXPECT_LE(std::abs(v.v), limits.speed + 1e-7);
    EXPECT_LE(std::abs(v.w), limits.rotation + 1e-7);
    EXPECT_LE(std::abs(v.v * v.w), limits.centrifugal + 1e-7);
    EXPECT_EQ(v.v, preview.take().v);
    p = predict(p, v, arc_time);
  }
  checkPose(p, goal);
}

TEST(Biarc, StopsAndCusp)
{
  EXPECT_EQ(fit::junction({1, 0}, {.2, 4}, .324), 0);
  EXPECT_LE(fit::junction({1, 0}, {.8, 1}, .324), .008 / .36);
  FittedTracker tracker({{}, {.3, 0, 0}, {.05, 0, 0}});
  ASSERT_TRUE(tracker.prepare({}, Limits{}, .324, clear));
  Pose p{};
  double farthest = 0;
  while (!tracker.done()) {
    p = predict(p, tracker.take(), arc_time);
    farthest = std::max(farthest, p.x);
  }
  EXPECT_NEAR(farthest, .3, 1e-6);
  checkPose(p, {.05, 0, 0});
}
TEST(Biarc, ExactTightSAndPartialRestart)
{
  std::vector<Pose> path{{}};
  for (double sign : {1., -1.}) {
    for (int i = 0; i < 12; ++i) {
      path.push_back(predict(path.back(), {.005, .05 * sign}, 1));
    }
  }
  const auto curve = fit::Fitter(path, 1, .324, clear).fit({});
  ASSERT_TRUE(curve);
  ASSERT_EQ(curve->size(), 2u);
  EXPECT_NEAR(curve->front().travel, .06, 1e-8);
  EXPECT_NEAR(curve->front().turn, .6, 1e-8);
  EXPECT_NEAR(curve->back().turn, -.6, 1e-8);
  FittedTracker tracker(path);
  ASSERT_TRUE(tracker.prepare({}, Limits{}, .324, clear));
  Pose p = predict({}, tracker.take(), arc_time * .4);
  tracker.invalidate();
  ASSERT_TRUE(tracker.prepare(p, Limits{}, .324, clear));
  while (!tracker.done()) {p = predict(p, tracker.take(), arc_time);}
  checkPose(p, path.back());
}

TEST(Biarc, RecoveryUsesOriginalLegAndPreservesEndpoint)
{
  for (double direction : {-1., 1.}) {
    const Pose goal{direction, 0, 0};
    FittedTracker tracker({{}, goal});
    ASSERT_TRUE(tracker.prepare({}, Limits{}, .324, clear));
    Pose p{};
    for (double shift : {.05, -.05, .05}) {
      p.y += shift;
      EXPECT_NEAR(tracker.offset(p), .05, 1e-8);
      ASSERT_TRUE(tracker.prepare(p, Limits{}, .324, clear));
      EXPECT_NEAR(tracker.deviation(p), std::abs(p.y), 1e-8);
      for (int j = 0; j < 5; ++j) {
        const auto cmd = tracker.take();
        EXPECT_GT(direction * cmd.v, 0.);
        p = predict(p, cmd, arc_time);
      }
    }
    while (!tracker.done()) {
      const auto cmd = tracker.take();
      EXPECT_GT(direction * cmd.v, 0.);
      p = predict(p, cmd, arc_time);
      EXPECT_LE(std::abs(p.y), .065);
    }
    checkPose(p, goal);
  }
}

TEST(Biarc, RecoveryBoundaryAndCollision)
{
  FittedTracker tracker({{}, {1, 0, 0}});
  Limits limits;
  for (double y : {.1499, .15, -.15}) {
    ASSERT_TRUE(tracker.prepare({.1, y, 0}, limits, .324, clear));
  }
  EXPECT_FALSE(tracker.prepare({.1, -.1501, 0}, limits, .324, clear));
  limits.max_deviation = .04;
  EXPECT_FALSE(tracker.prepare({.1, .05, 0}, limits, .324, clear));
  auto wall = [](Pose p) {return p.x > .2 && p.x < .25;};
  EXPECT_FALSE(tracker.prepare({.1, .05, 0}, Limits{}, .324, wall));
}

TEST(Biarc, BlendPreservesPivot)
{
  const Pose turn{.2, 0, fit::pi / 2};
  std::vector<Pose> path{{}, {.2, 0, 0}, turn, {.2, 1, turn.yaw}};
  fit::blend(path, {0, .05, 0}, 1);
  ASSERT_GE(path.size(), 4u);
  checkPose(path[path.size() - 3], {.2, 0, 0});
  checkPose(path[path.size() - 2], turn);
  checkPose(path.back(), {.2, 1, turn.yaw});
}

TEST(Biarc, DeviationFollowsProgressAroundHairpin)
{
  const double half_pi = fit::pi / 2;
  FittedTracker tracker({{}, {.5, 0, 0}, {.5, 0, half_pi}, {.5, .4, half_pi},
    {.5, .4, fit::pi}, {0, .4, fit::pi}});
  Pose p{};
  ASSERT_TRUE(tracker.prepare(p, Limits{}, .324, clear));
  while (!tracker.done()) {
    p = predict(p, tracker.take(), arc_time);
    ASSERT_TRUE(tracker.deviation(p) < .011);
  }
  EXPECT_NEAR(tracker.deviation({0, .35, fit::pi}), .05, 1e-6);
}

TEST(Biarc, MovingRefitUsesParentSpeedButRespectsBraking)
{
  Limits limits;
  limits.speed = .3;
  for (double d : {-1., 1.}) {
    FittedTracker tracker({{}, {d, 0, 0}});
    ASSERT_TRUE(tracker.prepare({}, limits, .324, clear));
    EXPECT_LT(d * tracker.take().v, .05);
    tracker.invalidate();
    ASSERT_TRUE(tracker.prepare({.1 * d, 0, 0}, limits, .324, clear, {.28 * d, 0}));
    EXPECT_GT(d * tracker.take().v, .25);
    tracker = FittedTracker({{.98 * d, 0, 0}, {d, 0, 0}});
    ASSERT_TRUE(tracker.prepare({.98 * d, 0, 0}, limits, .324, clear, {.28 * d, 0}));
    EXPECT_LT(d * tracker.take().v, .15);
  }
}

TEST(Biarc, RoundBendAtSpeedAndArriveAligned)
{
  Limits limits;
  limits.speed = .30;
  limits.rotation = 1.15;
  limits.deceleration = .6;
  for (double d : {-1., 1.}) {
    std::vector<Pose> path{{}, {.7 * d, 0, 0}};
    for (int i = 1; i <= 60; ++i) {
      path.push_back(predict(path.back(), {d, 2.}, fit::pi / 240));
    }
    FittedTracker tracker(path);
    ASSERT_TRUE(tracker.prepare({}, limits, .324, clear));
    Pose p{};
    double travel = 0, slow_turn = 0, worst = 0;
    while (!tracker.done()) {
      const auto v = tracker.take();
      if (travel > .25 && travel < 1.2) {EXPECT_GT(d * v.v, .25);}
      if (std::abs(v.v) < .05) {slow_turn += std::abs(v.w) * arc_time;}
      EXPECT_LE(std::abs(v.v * v.w), limits.centrifugal + 1e-7);
      EXPECT_LE(std::abs(v.w), limits.rotation + 1e-7);
      p = predict(p, v, arc_time);
      travel += std::abs(v.v) * arc_time;
      worst = std::max(worst, tracker.deviation(p));
    }
    EXPECT_LT(slow_turn, fit::pi / 36);
    EXPECT_GT(worst, fit::corridor);
    EXPECT_LE(worst, .1);
    checkPose(p, path.back());

    // A wall just outside the original corridor rules out a wide fit.
    const auto wall = [](Pose q) {
        return q.x * q.x < .7 * .7 && std::abs(q.y) > .010;
      };
    FittedTracker narrow(path);
    ASSERT_TRUE(narrow.prepare({}, limits, .324, wall));
    p = {};
    while (!narrow.done()) {
      p = predict(p, narrow.take(), arc_time);
      EXPECT_FALSE(wall(p));
    }
    checkPose(p, path.back());
  }
}

TEST(Biarc, InteriorDeviationRequiresSubdivision)
{
  const std::vector<Pose> path{{}, {.1, .1, fit::pi / 2}};
  double error = 0;
  EXPECT_FALSE(fit::follows({{.1 * fit::pi / 2, fit::pi / 2}}, {}, path, 0, 1, error));
}
}  // namespace
}  // namespace arips_controller
