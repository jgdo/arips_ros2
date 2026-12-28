#pragma once

#include <chrono>
#include <mutex>
#include <nav2_costmap_2d/costmap_2d_ros.hpp>
#include <nav2_costmap_2d/static_layer.hpp>
#include <thread>

namespace arips_controller
{
using Steady = std::chrono::steady_clock;

class SegmentCostmap : public nav2_costmap_2d::Costmap2DROS
{
public:
  using Costmap2DROS::Costmap2DROS;

  struct RefreshStats
  {
    uint64_t count = 0;
    double duration_ms = 0;
  };

  template<class Diagnostics>
  void sampleLayers(Diagnostics & msg)
  {
    for (const auto & layer : *getLayeredCostmap()->getPlugins()) {
      const auto name = layer->getName();
      if (name == "static_layer") {
        msg.static_layer_current = layer->isCurrent();
      } else if (name == "obstacle_layer") {
        msg.obstacle_layer_current = layer->isCurrent();
      } else if (name == "inflation_layer") {
        msg.inflation_layer_current = layer->isCurrent();
      }
    }
  }

  bool currentForControl(RefreshStats & stats)
  {
    if (isCurrent()) {return true;}

    // Lyrical StaticLayer marks every subsequent full map pending until
    // updateBounds(), even for an identical grid. Consume it before checking
    // the queue. Never grant a grace period to a stale observation or filter.
    for (const auto & layer : *getLayeredCostmap()->getPlugins()) {
      if (!layer->isCurrent() && !dynamic_cast<nav2_costmap_2d::StaticLayer *>(layer.get())) {
        return false;
      }
    }
    for (const auto & filter : *getLayeredCostmap()->getFilters()) {
      if (!filter->isCurrent()) {return false;}
    }

    // Serialize with Costmap2DROS::mapUpdateLoop, including its publication
    // bounds. When the 10 Hz update and control tick coincide, allow the
    // running update to finish, but never wait a whole control period.
    const auto deadline = Steady::now() + std::chrono::milliseconds(5);
    std::unique_lock lock(_dynamic_parameter_mutex, std::defer_lock);
    while (!lock.try_lock()) {
      if (isCurrent()) {return true;}
      if (Steady::now() >= deadline) {return false;}
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    if (isCurrent()) {return true;}
    if (!getTfBuffer()->canTransform(getGlobalFrameID(), getBaseFrameID(), tf2::TimePointZero)) {
      return false;
    }
    const auto start = Steady::now();
    updateMap();
    stats.duration_ms = std::chrono::duration<double, std::milli>(Steady::now() - start).count();
    ++stats.count;
    return isCurrent();
  }
};
}  // namespace arips_controller
