#include "../src/path_tracker.hpp"
#include <gtest/gtest.h>
#include <random>

namespace arips_controller
{
namespace
{
const auto clear = [](Pose) {return false;};

struct Result
{
  PathTracker::Phase phase;
  double xy, yaw, time, worst_ratio, deviation;
  int stops;
};

// Base with 40 ms delay, 2 m/s² wheel ramps and wheels that roll too far.
Result simulate(const std::vector<Pose> & points, double scale, double estimate, double jump)
{
  TrackingParams params;
  auto path = std::make_shared<ReferencePath>(ReferencePath::build(points, params, clear));
  EXPECT_EQ(path->error, "");
  PathTracker tracker(path, params);
  CommandHistory history;
  std::mt19937 random(7);
  std::uniform_real_distribution<double> uniform(0, 1);
  Pose truth = points.front(), shift{};
  Velocity wheels{};
  std::deque<Velocity> pipe(40, Velocity{});
  Result r{PathTracker::Phase::Drive, 0, 0, 0, 1e9, 0, 0};
  bool moving = false;
  for (int tick = 0; tick < 2500; ++tick) {
    const double now = tick * params.period;
    auto seen = [&] {return Pose{truth.x + shift.x, truth.y + shift.y, truth.yaw + shift.yaw};};
    if (jump && tick % 25 == 12) {
      const auto before = seen();
      const double a = 2 * fit::pi * uniform(random), d = jump * (.25 + .75 * uniform(random));
      shift = {d * std::cos(a), d * std::sin(a), .02 * (uniform(random) - .5)};
      tracker.correct(before, seen());
    }
    const bool rest = peak(wheels, params.wheel_distance) < 1e-4 && !tracker.last().v &&
      !tracker.last().w;
    const Pose raw = history.predict(seen(), now - params.latency, now);
    const size_t leg = tracker.leg();
    const auto out = tracker.step(raw, params.period, 9, rest);
    r.phase = out.phase;
    r.time = now;
    if (out.phase == PathTracker::Phase::Done || out.phase == PathTracker::Phase::Failed) {break;}
    if (tracker.leg() < path->legs.size() && leg == tracker.leg() &&
      path->legs[leg].direction && tracker.progress() > .12 &&
      path->legs[leg].length - tracker.progress() > .03)
    {
      const double allowed = path->legs[leg].speed(tracker.progress());
      r.worst_ratio = std::min(r.worst_ratio, std::abs(out.cmd.v) / allowed);
      r.deviation = std::max(r.deviation, std::abs(out.lateral));
    }
    if (moving && rest) {++r.stops;}
    moving = !rest;
    history.add(now, out.cmd);
    const Velocity sent{out.cmd.v / estimate, out.cmd.w};
    for (int ms = 0; ms < 40; ++ms) {
      pipe.push_back(sent);
      const auto target = pipe.front();
      pipe.pop_front();
      const double dv = target.v - wheels.v, dw = target.w - wheels.w;
      const double change = peak({dv, dw}, params.wheel_distance);
      const double u = change > .002 ? .002 / change : 1;
      wheels = {wheels.v + u * dv, wheels.w + u * dw};
      truth = predict(truth, {wheels.v * scale, wheels.w}, .001);
    }
  }
  r.xy = std::hypot(truth.x + shift.x - points.back().x, truth.y + shift.y - points.back().y);
  r.yaw = std::abs(angle(truth.yaw + shift.yaw - points.back().yaw));
  return r;
}

std::vector<Pose> bend(double radius, double angle, int direction = 1, double lead = .5)
{
  std::vector<Pose> p{{0, 0, 0}, {direction * lead, 0, 0}};
  const auto start = p.back();
  for (int i = 1; i <= 30; ++i) {
    p.push_back(predict(start, {direction * radius * std::abs(angle), angle}, i / 30.));
  }
  return p;
}

std::vector<Pose> sBend(double radius)
{
  auto p = bend(radius, 1.2);
  const auto start = p.back();
  for (int i = 1; i <= 30; ++i) {
    p.push_back(predict(start, {radius * 1.2, -1.2}, i / 30.));
  }
  p.push_back(predict(p.back(), {.4, 0}, 1));
  return p;
}

std::vector<std::pair<const char *, std::vector<Pose>>> routes()
{
  return {
    {"straight", {{0, 0, 0}, {2, 0, 0}}},
    {"short", {{0, 0, 0}, {.12, 0, 0}}},
    {"reverse", {{0, 0, 0}, {-.8, 0, 0}}},
    {"bend", bend(.5, 1.5708)},
    {"tight bend", bend(.15, 3.)},
    {"reverse bend", bend(.4, 1.2, -1)},
    {"S", sBend(.4)},
    {"tight S", sBend(.12)},
    {"pivot", {{0, 0, 0}, {0, 0, 2.}}},
    {"half turn", {{0, 0, 0}, {0, 0, 1.}, {0, 0, 2.}, {0, 0, 3.1}}},
    {"corner", {{0, 0, 0}, {.6, 0, 0}, {.6, 0, 1.5708}, {.6, .6, 1.5708}}},
    {"out and back", {{0, 0, 0}, {.5, 0, 0}, {.1, 0, 0}}},
    {"nearby", {{0, 0, 0}, {.015, .01, .4}}},
    {"final pivot", {{0, 0, 0}, {.5, 0, 0}, {.5, 0, -1.}}},
  };
}

TEST(PathTracker, slowsDownCloseToObstacles)
{
  TrackingParams params;
  EXPECT_DOUBLE_EQ(obstacleLimit(.1, params).v, .1);
  EXPECT_DOUBLE_EQ(obstacleLimit(.3, params).v, .1);
  EXPECT_NEAR(obstacleLimit(.35, params).v, .2, 1e-9);
  EXPECT_NEAR(obstacleLimit(.35, params).w, params.max_rot_vel * 2 / 3, 1e-9);
  EXPECT_DOUBLE_EQ(obstacleLimit(.4, params).v, params.max_vel);
  EXPECT_DOUBLE_EQ(obstacleLimit(INFINITY, params).w, params.max_rot_vel);
  params.max_vel = .05;  // Never faster than max_vel.
  EXPECT_DOUBLE_EQ(obstacleLimit(.1, params).v, .05);
  params.max_vel = .3;

  const auto limit = obstacleLimit(.2, params);
  for (const auto & points : {bend(.5, 1.5708), bend(.15, 3.),
      std::vector<Pose>{{0, 0, 0}, {0, 0, 2.}}})
  {
    PathTracker tracker(std::make_shared<ReferencePath>(
        ReferencePath::build(points, params, clear)), params);
    tracker.setLimit(limit);
    Pose pose{};
    double v = 0, w = 0;
    auto phase = PathTracker::Phase::Drive;
    for (int i = 0; i < 2500 && phase != PathTracker::Phase::Done; ++i) {
      const bool rest = !tracker.last().v && !tracker.last().w;
      const auto out = tracker.step(pose, params.period, 9, rest);
      phase = out.phase;
      v = std::max(v, std::abs(out.cmd.v));
      w = std::max(w, std::abs(out.cmd.w));
      pose = predict(pose, out.cmd, params.period);
    }
    EXPECT_EQ(phase, PathTracker::Phase::Done);
    EXPECT_LE(v, limit.v + 1e-9);
    EXPECT_LE(w, limit.w + 1e-9);
    EXPECT_GT(std::max(v / limit.v, w / limit.w), .95);
  }
}

// The robot stands turned away from the path, for example after a pause.
TEST(PathTracker, turningTowardsThePathKeepsTheLeg)
{
  TrackingParams params;
  auto path = std::make_shared<ReferencePath>(
    ReferencePath::build({{0, 0, 0}, {1, 0, 0}}, params, clear));
  ASSERT_EQ(path->error, "");
  PathTracker tracker(path, params);
  Pose pose{0, 0, 2 * params.align_angle};
  auto phase = PathTracker::Phase::Drive;
  for (int i = 0; i < 1000 && phase != PathTracker::Phase::Done; ++i) {
    const bool rest = !tracker.last().v && !tracker.last().w;
    const auto out = tracker.step(pose, params.period, 9, rest);
    phase = out.phase;
    ASSERT_NE(phase, PathTracker::Phase::Failed);
    if (tracker.leg()) {ASSERT_GT(pose.x, .98) << "leg skipped";}
    pose = predict(pose, out.cmd, params.period);
  }
  EXPECT_EQ(phase, PathTracker::Phase::Done);
  EXPECT_NEAR(pose.x, 1, .01);
  EXPECT_NEAR(pose.y, 0, .01);
}

TEST(ReferencePath, EndsExactlyAtTheGoal)
{
  for (const auto & [name, points] : routes()) {
    SCOPED_TRACE(name);
    const auto path = ReferencePath::build(points, {}, clear);
    ASSERT_EQ(path.error, "");
    if (path.legs.empty()) {continue;}  // Heading only.
    EXPECT_LT(fit::distance(path.legs.back().end, points.back()), 1e-4);
    EXPECT_NEAR(angle(path.legs.back().end.yaw - points.back().yaw), 0, 1e-4);
    for (const auto & leg : path.legs) {
      for (size_t i = 0; i < leg.pieces.size(); ++i) {
        const auto & p = leg.pieces[i];
        EXPECT_GT(p.speed, 0);
        EXPECT_LE(p.speed * std::abs(p.curvature), 1.15 + 1e-9);
        EXPECT_LE(p.speed * p.speed * std::abs(p.curvature), .2 + 1e-9);
      }
    }
  }
}

TEST(ReferencePath, KeepsPivotsWhole)
{
  const auto corner = ReferencePath::build(
    {{0, 0, 0}, {.6, 0, 0}, {.6, 0, .8}, {.6, 0, 1.5708}, {.6, .6, 1.5708}}, {}, clear);
  ASSERT_EQ(corner.legs.size(), 3u);
  EXPECT_EQ(corner.legs[1].direction, 0);
  EXPECT_NEAR(corner.legs[1].turn, 1.5708, 1e-6);
  EXPECT_EQ(ReferencePath::build({{0, 0, 0}, {.02, .01, .4}}, {}, clear).legs.size(), 0u);
}

TEST(PathTracker, ReachesTheGoalWithoutDips)
{
  // With the robot's starting estimate, then with no compensation at all.
  for (const double estimate : {1.09, 1.}) {
    for (const auto & [name, points] : routes()) {
      SCOPED_TRACE(name);
      const auto r = simulate(points, 1.1, estimate, 0);
      EXPECT_EQ(r.phase, PathTracker::Phase::Done);
      EXPECT_LE(r.xy, estimate > 1 ? .02 : .03);
      EXPECT_LE(r.yaw, .0524);
      EXPECT_GE(r.worst_ratio, .7);
    }
  }
}

TEST(PathTracker, LocalizationShiftsDoNotCauseBraking)
{
  for (const auto & [name, points] : routes()) {
    SCOPED_TRACE(name);
    const auto r = simulate(points, 1.1, 1.09, .04);
    EXPECT_EQ(r.phase, PathTracker::Phase::Done);
    EXPECT_LE(r.xy, .05);
    EXPECT_GE(r.worst_ratio, .7);
  }
}

TEST(PathTracker, StopKeepsProgressAndResumes)
{
  const TrackingParams params;
  const std::vector<Pose> points{{0, 0, 0}, {1, 0, 0}};
  auto path = std::make_shared<ReferencePath>(ReferencePath::build(points, params, clear));
  PathTracker tracker(path, params);
  Pose pose{};
  for (int i = 0; i < 40; ++i) {pose = predict(pose, tracker.step(pose, .04, 9, i == 0).cmd, .04);}
  EXPECT_GT(tracker.last().v, .25);
  int ticks = 0;
  while (tracker.last().v) {
    pose = predict(pose, tracker.step(pose, .04, 0, false).cmd, .04);
    ASSERT_LT(++ticks, 10);
  }
  const double progress = tracker.progress();
  EXPECT_GT(progress, .2);
  EXPECT_GT(tracker.step(pose, .04, 9, true).cmd.v, 0);
  EXPECT_GE(tracker.progress(), progress);
}

TEST(PathTracker, ReportsAMissInsteadOfDrivingAgain)
{
  const TrackingParams params;
  const std::vector<Pose> points{{0, 0, 0}, {.3, 0, 0}};
  auto path = std::make_shared<ReferencePath>(ReferencePath::build(points, params, clear));
  PathTracker tracker(path, params);
  Pose pose{};
  auto out = tracker.step(pose, .04, 9, true);
  for (int i = 0; i < 500 && tracker.leg() == 0; ++i) {
    pose = predict(pose, out.cmd, .04);
    out = tracker.step(pose, .04, 9, !out.cmd.v && !out.cmd.w);
  }
  tracker.correct(pose, {pose.x, .1, 0});
  EXPECT_EQ(tracker.step({pose.x, .1, 0}, .04, 9, true).phase, PathTracker::Phase::Failed);
}

TEST(PathTracker, VisitsTheRestOfTheRoute)
{
  const TrackingParams params;
  // One metre forward, a quarter turn, half a metre forward.
  std::vector<Pose> points;
  for (int i = 0; i <= 20; ++i) {points.push_back({i * .05, 0, 0});}
  points.push_back({1, 0, fit::pi / 2});
  for (int i = 1; i <= 10; ++i) {points.push_back({1, i * .05, fit::pi / 2});}
  auto path = std::make_shared<ReferencePath>(ReferencePath::build(points, params, clear));
  ASSERT_TRUE(path->error.empty());
  PathTracker tracker(path, params);
  Pose pose{};
  for (int i = 0; i < 60; ++i) {pose = predict(pose, tracker.step(pose, .04, 9, i == 0).cmd, .04);}
  ASSERT_GT(tracker.progress(), .3);

  std::vector<Pose> seen;
  double last = 0;
  tracker.ahead([&](Pose p, double travel) {
    if (!seen.empty()) {
      EXPECT_LT(fit::distance(seen.back(), p), .021);
      EXPECT_LT(std::abs(angle(p.yaw - seen.back().yaw)), .06);
    }
    EXPECT_GE(travel, last);
    seen.push_back(p);
    last = travel;
    return true;
  });
  ASSERT_FALSE(seen.empty());
  EXPECT_NEAR(seen.front().x, tracker.progress(), .01);
  EXPECT_LT(fit::distance(seen.back(), points.back()), 1e-3);
  EXPECT_NEAR(last, tracker.remaining(), 1e-6);

  int visits = 0;
  tracker.ahead([&](Pose, double) {return ++visits < 3;});
  EXPECT_EQ(visits, 3);
}

TEST(Takeover, IgnoresOnlyEarlyStops)
{
  EXPECT_FALSE(isTakeover({0, 0}, .3));
  EXPECT_TRUE(isTakeover({0, 0}, .6));
  EXPECT_TRUE(isTakeover({.1, 0}, .1));
  EXPECT_TRUE(isTakeover({0, -.2}, .1));
}

TEST(WheelScale, ConvergesOnStraightsAndIgnoresTurns)
{
  WheelScale scale(1.);
  for (int i = 0; i < 2000; ++i) {
    scale.update({i * .01, 0, 0}, {i * .011, .002 * std::sin(i), 0});
  }
  EXPECT_NEAR(scale.value(), 1.1, .005);
  scale.reset();
  const double before = scale.value();
  for (int i = 0; i < 200; ++i) {scale.update({0, 0, i * .05}, {i * .01, 0, i * .05});}
  EXPECT_EQ(scale.value(), before);
}
}  // namespace
}  // namespace arips_controller
