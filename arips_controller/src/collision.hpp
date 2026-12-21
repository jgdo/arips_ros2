#pragma once

#include "motion.hpp"
#include <nav2_costmap_2d/costmap_2d.hpp>
#include <nav2_costmap_2d/cost_values.hpp>
#include <nav2_costmap_2d/footprint.hpp>

namespace arips_controller
{
struct CollisionContact
{
  std::vector<geometry_msgs::msg::Point> outline, lethal, unknown;
};

// Caller holds the local map mutex across all trials for one command.
class FootprintCheck
{
  using Polygon = std::vector<geometry_msgs::msg::Point>;
  nav2_costmap_2d::Costmap2D & map_;
  const Polygon & footprint_;
  Pose transform_;
  Polygon oriented_;
  std::vector<nav2_costmap_2d::MapLocation> cells_;

public:
  std::vector<CollisionContact> contacts;

  FootprintCheck(nav2_costmap_2d::Costmap2D & map, const Polygon & footprint, Pose transform)
  : map_(map), footprint_(footprint), transform_(transform) {}

  bool aboveThreshold(Pose pose, int64_t threshold) const
  {
    const auto center = localPose(pose);
    unsigned int x, y;
    return map_.worldToMap(center.x, center.y, x, y) && map_.getCost(x, y) > threshold;
  }

  bool operator()(Pose pose)
  {
    if (footprint_.size() < 3) {
      return true;
    }
    const auto center = localPose(pose);
    oriented_.clear();
    nav2_costmap_2d::transformFootprint(
      center.x, center.y, center.yaw, footprint_, oriented_);
    cells_.clear();
    // Include interior cells as well as the outline. Reject unmapped space.
    if (!map_.getMapRegionOccupiedByPolygon(oriented_, cells_) || cells_.empty()) {
      contacts.push_back({oriented_, {}, {}});
      return true;
    }
    CollisionContact * hit = nullptr;
    for (const auto & cell : cells_) {
      if (cell.cost < nav2_costmap_2d::LETHAL_OBSTACLE) {
        continue;
      }
      if (!hit) {
        hit = &contacts.emplace_back();
        hit->outline = oriented_;
      }
      auto & points = cell.cost == nav2_costmap_2d::NO_INFORMATION ? hit->unknown : hit->lethal;
      auto & point = points.emplace_back();
      map_.mapToWorld(cell.x, cell.y, point.x, point.y);
    }
    return hit != nullptr;
  }

private:
  Pose localPose(Pose pose) const
  {
    const double c = std::cos(transform_.yaw), s = std::sin(transform_.yaw);
    return {transform_.x + c * pose.x - s * pose.y, transform_.y + s * pose.x + c * pose.y,
      transform_.yaw + pose.yaw};
  }
};
}  // namespace arips_controller
