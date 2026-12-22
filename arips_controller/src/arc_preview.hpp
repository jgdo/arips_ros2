#pragma once

#include "segment_queue.hpp"
#include <visualization_msgs/msg/marker_array.hpp>

namespace arips_controller
{
class ArcPreview
{
  using Marker = visualization_msgs::msg::Marker;
  using Point = geometry_msgs::msg::Point;
  std_msgs::msg::Header header_;
  std::vector<Point> labels_;

  Marker & add(const char * ns, int type, int id)
  {
    auto & marker = output.markers.emplace_back();
    marker.header = header_;
    marker.ns = ns;
    marker.id = id;
    marker.type = type;
    marker.pose.orientation.w = 1;
    marker.lifetime.nanosec = 500000000;
    return marker;
  }

  // In-place turns have no centerline length. Trace the sweep of a point
  // 18 cm ahead of the wheel center so the change in heading is visible.
  static Point point(Pose p, double radius)
  {
    Point result;
    result.x = p.x + radius * std::cos(p.yaw);
    result.y = p.y + radius * std::sin(p.yaw);
    result.z = 0.30;
    return result;
  }

  Point labelPosition(Point end, double axis)
  {
    // At crawl speed endpoints can be only 3 mm apart. Stagger the labels
    // normal to the arc and connect each label to its own boundary.
    Point p = end;
    for (int i = 0; i < 40; ++i) {
      const double offset = (i % 2 ? -1 : 1) * (0.024 + 0.022 * (i / 2));
      p.x = end.x + offset * std::cos(axis);
      p.y = end.y + offset * std::sin(axis);
      if (std::none_of(labels_.begin(), labels_.end(), [&](const Point & other) {
          return std::abs(p.x - other.x) < 0.048 && std::abs(p.y - other.y) < 0.020;
        })) {break;}
    }
    labels_.push_back(p);
    return p;
  }

public:
  visualization_msgs::msg::MarkerArray output;
  Pose pose;

  ArcPreview(std_msgs::msg::Header header, Pose start) : header_(std::move(header)), pose(start) {}

  void trace(const FittedTracker & cursor)
  {
    auto line = [&](const char * name, float r, float g, float b, double width) {
        auto & m = add(name, Marker::LINE_STRIP, 0);
        m.color.r = r;
        m.color.g = g;
        m.color.b = b;
        m.color.a = .75f;
        m.scale.x = width;
      };
    const auto i = output.markers.size();
    line("reference", 1, .2f, .8f, .006);
    line("fitted", .1f, .9f, .9f, .003);
    cursor.trace([&](Pose p, bool reference) {
        output.markers[i + (reference ? 0 : 1)].points.push_back(point(p, 0));
      });
  }

  void append(Velocity v, double duration, int32_t id, bool active, bool predicted)
  {
    if (duration <= 0 || (v.v == 0 && v.w == 0)) {return;}
    std_msgs::msg::ColorRGBA color;
    color.r = predicted ? 1.f : 0.06f;
    color.g = active ? 0.95f : (predicted ? 0.46f : 0.38f);
    color.b = active ? 0.30f : (predicted ? 0.04f : 1.f);
    color.a = 1;
    const auto slot = static_cast<int>(labels_.size());
    const double radius = v.v == 0 ? 0.18 : 0.;
    auto & line = add("arcs", Marker::LINE_STRIP, slot);
    line.color = color;
    line.scale.x = active ? 0.008 : 0.005;
    for (int i = 0; i <= 5; ++i) {
      line.points.push_back(point(predict(pose, v, duration * i / 5), radius));
    }
    pose = predict(pose, v, duration);
    const auto end = line.points.back();
    auto & dot = add("boundaries", Marker::SPHERE, slot);
    dot.color = color;
    dot.pose.position = end;
    dot.scale.x = dot.scale.y = dot.scale.z = 0.009;

    const auto label = labelPosition(end, pose.yaw + (radius ? 0 : std::numbers::pi / 2));
    auto & leader = add("leaders", Marker::LINE_LIST, slot);
    leader.color = color;
    leader.color.a = 0.55f;
    leader.scale.x = 0.001;
    leader.points = {end, label};
    auto & text = add("segment_ids", Marker::TEXT_VIEW_FACING, slot);
    text.color = color;
    text.pose.position = label;
    text.pose.position.z += 0.01;
    text.scale.z = 0.015;
    text.text = (predicted ? "~" : "") + std::to_string(id);
  }

  void trim(size_t & previous)
  {
    for (size_t i = labels_.size(); i < previous; ++i) {
      for (const char * ns : {"arcs", "boundaries", "leaders", "segment_ids"}) {
        add(ns, 0, i).action = Marker::DELETE;
      }
    }
    previous = labels_.size();
  }
};
}  // namespace arips_controller
