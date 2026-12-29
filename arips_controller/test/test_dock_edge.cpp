#include "../src/dock_edge.hpp"

#include <functional>
#include <gtest/gtest.h>
#include <random>

using namespace arips_controller;

namespace
{
constexpr double deg = std::numbers::pi / 180;
const EdgeParams params;

struct World
{
  Edge edge{{1., 2.}, .7};
  double from = -.6, to = .6;  // Extent along the edge.
  std::mt19937 random{1};

  Point at(double along, double behind) const
  {
    return {edge.point.x + behind * std::cos(edge.yaw) - along * std::sin(edge.yaw),
      edge.point.y + behind * std::sin(edge.yaw) + along * std::cos(edge.yaw)};
  }

  std::vector<EdgeScan> lidar(double noise, double behind = 0, int count = 5)
  {
    std::normal_distribution<> error(0, noise);
    std::vector<EdgeScan> scans(count);
    for (auto & scan : scans) {
      for (double a = from; a <= to; a += .0065) {
        scan.points.push_back(at(a, behind + (noise ? error(random) : 0)));
      }
    }
    return scans;
  }

  // Mean of the visible surface in 3 cm voxels, with a random grid.
  std::vector<EdgeScan> kinect(int count = 5)
  {
    std::uniform_real_distribution<> phase(0, .03);
    std::vector<EdgeScan> scans(count);
    for (auto & scan : scans) {
      scan.surface = true;
      const double first = phase(random);
      for (double a = from; a <= to; a += .03) {
        scan.points.push_back(at(a, first / 2));
        for (double b = first; b < .4; b += .03) {scan.points.push_back(at(a, b + .015));}
      }
    }
    return scans;
  }

  Pose goal(double turned, double behind = -.1) const
  {
    const auto p = at(0, behind);
    return {p.x, p.y, edge.yaw + turned};
  }
};

void expectEdge(const std::optional<Edge> & found, const World & w, double distance, double yaw)
{
  ASSERT_TRUE(found);
  EXPECT_NEAR(found->distance(w.at(0, 0)), 0, distance);
  EXPECT_NEAR(angle(found->yaw - w.edge.yaw), 0, yaw);
}
}  // namespace

TEST(DockEdge, TiltedAndNoisy)
{
  for (const double turned : {-30., -20., -5., 0., 10., 20., 30.}) {
    for (const double noise : {0., .01}) {
      World w;
      SCOPED_TRACE(testing::Message() << turned << " deg, noise " << noise);
      expectEdge(findEdge(w.lidar(noise), w.goal(turned * deg), params), w, .004, 1 * deg);
    }
  }
}

TEST(DockEdge, Outliers)
{
  World w;
  auto scans = w.lidar(.005);
  scans[0].points.push_back(w.at(.05, -.12));
  scans[2].points.push_back(w.at(-.11, -.2));
  expectEdge(findEdge(scans, w.goal(0), params), w, .003, 1 * deg);
}

TEST(DockEdge, CornerUsesTheNearerPart)
{
  World w;
  w.from = -.02;
  auto scans = w.lidar(.003);
  World wall = w;
  wall.from = -.6;
  wall.to = -.02;
  for (const auto & scan : wall.lidar(.003, .15)) {scans.push_back(scan);}
  expectEdge(findEdge(scans, w.goal(0), params), w, .004, 2 * deg);
}

TEST(DockEdge, TabletopBeforeItsLegs)
{
  World w;
  auto scans = w.lidar(.005, .10);
  for (const auto & scan : w.kinect(20)) {scans.push_back(scan);}
  expectEdge(findEdge(scans, w.goal(8 * deg), params), w, .01, 2 * deg);
}

TEST(DockEdge, NothingThere)
{
  World w;
  EXPECT_FALSE(findEdge({}, w.goal(0), params));
  EXPECT_FALSE(findEdge(w.lidar(0, .5), w.goal(0), params));
  // Two table legs.
  World leg = w;
  leg.from = -.15;
  leg.to = -.12;
  auto scans = leg.lidar(0);
  leg.from = .12;
  leg.to = .15;
  for (const auto & scan : leg.lidar(0)) {scans.push_back(scan);}
  EXPECT_FALSE(findEdge(scans, w.goal(0), params));
}

TEST(DockEdge, DockPose)
{
  World w;
  const auto pose = dockPose(w.edge, w.goal(.3, .05), params.front, .3);
  EXPECT_NEAR(w.edge.distance({pose.x, pose.y}), params.front + .3, 1e-9);
  EXPECT_NEAR(pose.yaw, w.edge.yaw, 1e-9);
}

namespace
{
struct Run
{
  DockTracker::Phase phase;
  DockTracker::Error error;
  double gap, time, yaw;
};

// The robot starts 0.30 m before the edge. seen(gap) and stuck(gap) change the world.
Run drive(
  std::function<bool(double)> visible, std::function<bool(double)> stuck,
  std::function<double(double)> shift = [](double) {return 0;},
  std::function<bool(double)> blocked = [](double) {return false;})
{
  const std::vector<Point> outline{{.094, -.087}, {.094, .087}, {-.029, .21}, {-.029, -.21}};
  const Edge edge{{1., 2.}, .7};
  DockTracker tracker(DockParams{}, outline, 0);
  Pose pose{1 - .394 * std::cos(.7), 2 - .394 * std::sin(.7), .7 - .15};
  // True distance, independent of what the tracker stores.
  const auto gap = [&] {
      double d = INFINITY;
      for (const auto & p : outline) {
        d = std::min(d, edge.distance(
            {pose.x + std::cos(pose.yaw) * p.x - std::sin(pose.yaw) * p.y,
              pose.y + std::sin(pose.yaw) * p.x + std::cos(pose.yaw) * p.y}));
      }
      return d;
    };
  Velocity cmd{0, 0};
  double t = 0;
  for (; t < 60 && tracker.phase() < DockTracker::Phase::Done; t += .04) {
    std::optional<Edge> seen;
    if (visible(gap())) {
      seen = edge;
      seen->point.x += shift(gap()) * std::cos(.7);
      seen->point.y += shift(gap()) * std::sin(.7);
    }
    const bool rest = !cmd.v && !cmd.w;
    cmd = tracker.step(pose, rest, .04, seen, blocked(gap()));
    EXPECT_LE(cmd.v, .0801);
    if (gap() < .049) {EXPECT_LE(cmd.v, .0301);}
    if (!stuck(gap())) {pose = predict(pose, cmd, .04);}
  }
  return {tracker.phase(), tracker.error(), gap(), t, angle(pose.yaw - .7)};
}
const auto always = [](double) {return true;};
const auto never = [](double) {return false;};
}  // namespace

TEST(DockTracker, Docks)
{
  const auto run = drive(always, never);
  EXPECT_EQ(run.phase, DockTracker::Phase::Done);
  EXPECT_NEAR(run.gap, 0, .002);
  EXPECT_NEAR(run.yaw, 0, .3 * deg);
}

TEST(DockTracker, EdgeVanishesClose)
{
  const auto run = drive([](double gap) {return gap > .045;}, never);
  EXPECT_EQ(run.phase, DockTracker::Phase::Done);
  EXPECT_NEAR(run.gap, 0, .002);
}

TEST(DockTracker, EdgeSeemsToMoveAwayClose)
{
  // Free space seems to grow. Nothing seen after the snapshot may count.
  const auto run = drive(always, never, [](double gap) {return gap < .049 ? .02 : 0;});
  EXPECT_NEAR(run.gap, 0, .002);
}

TEST(DockTracker, EdgeVanishesEarly)
{
  for (const bool jump : {false, true}) {
    const auto run = drive([&](double gap) {return jump || gap > .15;}, never,
        [&](double gap) {return gap < .15 ? .10 : 0;});
    EXPECT_EQ(run.error, DockTracker::Error::NoEdge);
    EXPECT_GT(run.gap, .12);
  }
}

TEST(DockTracker, StopsPushing)
{
  auto run = drive(always, [](double gap) {return gap < .035;});
  EXPECT_EQ(run.error, DockTracker::Error::Stuck);
  EXPECT_LT(run.time, 12);
  run = drive(always, [](double gap) {return gap < .01;});
  EXPECT_EQ(run.phase, DockTracker::Phase::Done);
}

TEST(DockTracker, Blocked)
{
  const auto run = drive(always, never, [](double) {return 0;},
      [](double gap) {return gap < .2;});
  EXPECT_EQ(run.error, DockTracker::Error::Blocked);
  EXPECT_GT(run.gap, .19);
}

TEST(DockTracker, NoEdge)
{
  const auto run = drive(never, never);
  EXPECT_EQ(run.error, DockTracker::Error::NoEdge);
  EXPECT_GT(run.gap, .25);
}
