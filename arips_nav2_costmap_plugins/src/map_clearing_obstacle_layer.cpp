#include "arips_nav2_costmap_plugins/map_clearing_obstacle_layer.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "nav2_costmap_2d/cost_values.hpp"
#include "pluginlib/class_list_macros.hpp"

using nav2_costmap_2d::FREE_SPACE;
using nav2_costmap_2d::LETHAL_OBSTACLE;
using nav2_costmap_2d::NO_INFORMATION;

namespace arips_nav2_costmap_plugins
{

void MapClearingObstacleLayer::onInitialize()
{
  auto node = node_.lock();
  if (!node) {
    throw std::runtime_error("MapClearingObstacleLayer: unable to lock lifecycle node");
  }
  min_views_ = node->declare_or_get_parameter(getFullName("min_views"), 3);
  keep_distance_ = node->declare_or_get_parameter(getFullName("keep_distance"), 0.1);
  cleared_time_ = node->declare_or_get_parameter(getFullName("cleared_time"), 60.0);
  merge_distance_ = node->declare_or_get_parameter(getFullName("merge_distance"), 0.0);
  if (min_views_ < 1 || !(keep_distance_ >= 0.0) || !(cleared_time_ > 0.0) ||
    !(merge_distance_ >= 0.0))
  {
    throw std::invalid_argument(
            "MapClearingObstacleLayer: min_views and cleared_time must be positive, "
            "keep_distance and merge_distance must not be negative");
  }
  ObstacleLayer::onInitialize();
  // Tell cells seen free apart from cells never seen, independent of
  // track_unknown_space, which would also change the map's unknown cells.
  setDefaultValue(NO_INFORMATION);
  resetMaps();
}

void MapClearingObstacleLayer::matchSize()
{
  std::lock_guard<Costmap2D::mutex_t> guard(*getMutex());
  ObstacleLayer::matchSize();
  views_.clear();
  shift_x_ = shift_y_ = 0;
}

void MapClearingObstacleLayer::reset()
{
  std::lock_guard<Costmap2D::mutex_t> guard(*getMutex());
  // Clearing forgets obstacles. Keep what the lidar has seen free, otherwise
  // outdated map obstacles would return until they are seen free again.
  ObstacleLayer::reset();
}

void MapClearingObstacleLayer::updateBounds(
  double robot_x, double robot_y, double robot_yaw,
  double * min_x, double * min_y,
  double * max_x, double * max_y)
{
  std::lock_guard<Costmap2D::mutex_t> guard(*getMutex());
  // Forget earlier free space. What is free afterwards was seen in this update.
  const auto cells = getSizeInCellsX() * getSizeInCellsY();
  std::replace(costmap_, costmap_ + cells, FREE_SPACE, NO_INFORMATION);

  const double old_x = getOriginX(), old_y = getOriginY();
  ObstacleLayer::updateBounds(robot_x, robot_y, robot_yaw, min_x, min_y, max_x, max_y);
  shift_x_ += std::llround((getOriginX() - old_x) / getResolution());
  shift_y_ += std::llround((getOriginY() - old_y) / getResolution());

  // The map obstacle returns only if its cell is part of the update.
  const double now = clock_->now().seconds();
  for (auto it = views_.begin(); it != views_.end(); ) {
    const double age = now - it->second.last;
    if (age >= 0.0 && age <= cleared_time_) {
      ++it;
      continue;
    }
    const int64_t row = (it->first + (int64_t{1} << 31)) >> 32;
    const int64_t column = it->first - row * (int64_t{1} << 32);
    const double x = getOriginX() + (column - shift_x_ + 0.5) * getResolution();
    const double y = getOriginY() + (row - shift_y_ + 0.5) * getResolution();
    touch(x, y, min_x, min_y, max_x, max_y);
    it = views_.erase(it);
  }
}

bool MapClearingObstacleLayer::obstacleNear(int mx, int my) const
{
  const int reach = static_cast<int>(std::floor(keep_distance_ / getResolution() + 1e-6));
  const int width = getSizeInCellsX(), height = getSizeInCellsY();
  for (int y = std::max(0, my - reach); y <= std::min(height - 1, my + reach); ++y) {
    for (int x = std::max(0, mx - reach); x <= std::min(width - 1, mx + reach); ++x) {
      if (costmap_[getIndex(x, y)] == LETHAL_OBSTACLE) {
        return true;
      }
    }
  }
  return false;
}

bool MapClearingObstacleLayer::seenFree(int mx, int my) const
{
  if (costmap_[getIndex(mx, my)] != NO_INFORMATION) {
    return costmap_[getIndex(mx, my)] == FREE_SPACE;
  }
  const int reach = static_cast<int>(std::floor(0.03 / getResolution() + 1e-6));
  const int width = getSizeInCellsX(), height = getSizeInCellsY();
  const auto freeTowards = [&](int dx, int dy) {
      for (int i = 1; i <= reach; ++i) {
        const int x = mx + i * dx, y = my + i * dy;
        if (x < 0 || y < 0 || x >= width || y >= height) {
          return false;
        }
        if (costmap_[getIndex(x, y)] != NO_INFORMATION) {
          return costmap_[getIndex(x, y)] == FREE_SPACE;
        }
      }
      return false;
    };
  for (const auto & [dx, dy] : {std::pair{1, 0}, {0, 1}, {1, 1}, {1, -1}}) {
    if (freeTowards(dx, dy) && freeTowards(-dx, -dy)) {
      return true;
    }
  }
  return false;
}

void MapClearingObstacleLayer::updateCosts(
  nav2_costmap_2d::Costmap2D & master_grid,
  int min_i, int min_j, int max_i, int max_j)
{
  std::lock_guard<Costmap2D::mutex_t> guard(*getMutex());
  if (enabled_) {
    if (footprint_clearing_enabled_) {
      setConvexPolygonCost(transformed_footprint_, FREE_SPACE);
    }
    const double now = clock_->now().seconds();
    for (int my = min_j; my < max_j; ++my) {
      for (int mx = min_i; mx < max_i; ++mx) {
        if (master_grid.getCost(mx, my) != LETHAL_OBSTACLE) {
          continue;
        }
        const auto seen = costmap_[getIndex(mx, my)];
        if (seen == LETHAL_OBSTACLE) {
          views_.erase(key(mx, my));
          continue;
        }
        auto view = views_.find(key(mx, my));
        if (seenFree(mx, my)) {
          if (view == views_.end()) {
            view = views_.emplace(key(mx, my), View{}).first;
          }
          view->second.count = std::min(view->second.count + 1, min_views_);
          view->second.last = now;
        }
        if (view != views_.end() && view->second.count >= min_views_ && !obstacleNear(mx, my)) {
          master_grid.setCost(mx, my, FREE_SPACE);
        }
      }
    }
  }
  if (enabled_ && merge_distance_ > 0.0) {
    mergeWithMap(master_grid, min_i, min_j, max_i, max_j);
  }
  ObstacleLayer::updateCosts(master_grid, min_i, min_j, max_i, max_j);
}

void MapClearingObstacleLayer::mergeWithMap(
  const nav2_costmap_2d::Costmap2D & map, int min_i, int min_j, int max_i, int max_j)
{
  const int reach = static_cast<int>(std::floor(merge_distance_ / getResolution() + 1e-6));
  // Outside the updated area, the map still contains earlier sensor obstacles.
  const auto wallNear = [&](int mx, int my) {
      for (int y = std::max(min_j, my - reach); y <= std::min(max_j - 1, my + reach); ++y) {
        for (int x = std::max(min_i, mx - reach); x <= std::min(max_i - 1, mx + reach); ++x) {
          if (map.getCost(x, y) == LETHAL_OBSTACLE) {
            return true;
          }
        }
      }
      return false;
    };
  for (int my = min_j; my < max_j; ++my) {
    for (int mx = min_i; mx < max_i; ++mx) {
      auto & cell = costmap_[getIndex(mx, my)];
      // The next scan marks it again if the map obstacle is gone by then.
      if (cell == LETHAL_OBSTACLE && wallNear(mx, my)) {
        cell = NO_INFORMATION;
      }
    }
  }
}

}  // namespace arips_nav2_costmap_plugins

PLUGINLIB_EXPORT_CLASS(
  arips_nav2_costmap_plugins::MapClearingObstacleLayer,
  nav2_costmap_2d::Layer)
