#pragma once

#include "motion.hpp"
#include <visualization_msgs/msg/marker_array.hpp>

namespace arips_controller
{
using Markers = visualization_msgs::msg::MarkerArray;
using Marker = visualization_msgs::msg::Marker;

inline Markers wheelIndicators(
  const std_msgs::msg::Header & header, Velocity velocity, double width, double duration)
{
  Markers array;
  array.markers.reserve(3);
  auto trace = [&](int id, double offset, Velocity motion, double horizon, int steps) {
      auto & line = array.markers.emplace_back();
      line.header = header;
      line.frame_locked = true;
      line.ns = "wheels";
      line.id = id;
      line.type = Marker::LINE_STRIP;
      line.lifetime.nanosec = 250000000;
      line.pose.orientation.w = 1;
      line.scale.x = id == 2 ? 0.005 : 0.012;
      line.color.a = line.color.r = 1;
      if (motion.v == 0) {
        line.action = Marker::DELETE;
        return;
      }
      line.points.reserve(steps + 1);
      for (int i = 0; i <= steps; ++i) {
        const auto p = predict({0, offset, 0}, motion, horizon * i / steps);
        auto & point = line.points.emplace_back();
        point.x = p.x;
        point.y = p.y;
        point.z = 0.04;
      }
    };
  for (int side : {-1, 1}) {
    const double offset = side * width / 2;
    trace(side > 0 ? 1 : 0, offset, {velocity.v - offset * velocity.w, velocity.w}, duration, 32);
  }

  // At unit speed one second traces one metre, including when reversing.
  Velocity center{};
  if (velocity.w != 0) {
    const double radius = std::abs(velocity.v / velocity.w);
    if (radius >= 0.05 && radius <= 5.0) {
      center = {std::copysign(1.0, velocity.v), velocity.w / std::abs(velocity.v)};
    }
  }
  trace(2, 0, center, 1.0, std::max(64, static_cast<int>(std::ceil(std::abs(center.w) * 12))));
  return array;
}
}  // namespace arips_controller
