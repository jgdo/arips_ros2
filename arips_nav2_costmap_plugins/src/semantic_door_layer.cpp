#include "arips_nav2_costmap_plugins/semantic_door_layer.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

#include "arips_nav2_costmap_plugins/line_rasterizer.hpp"
#include "geometry_msgs/msg/point.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "rclcpp/logging.hpp"
#include "rclcpp/qos.hpp"
#include "tf2/exceptions.hpp"
#include "tf2/time.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

namespace arips_nav2_costmap_plugins
{

SemanticDoorLayer::SemanticDoorLayer() = default;

void SemanticDoorLayer::onInitialize()
{
  auto node = node_.lock();
  if (!node) {
    throw std::runtime_error("SemanticDoorLayer: unable to lock lifecycle node");
  }

  enabled_ = node->declare_or_get_parameter(getFullName("enabled"), true);
  semantic_map_topic_ = node->declare_or_get_parameter(
    getFullName("semantic_map_topic"), std::string("/semantic_map"));
  transform_tolerance_ = node->declare_or_get_parameter(
    getFullName("transform_tolerance"), 0.5);
  door_thickness_ = node->declare_or_get_parameter(
    getFullName("door_thickness"), 0.0);
  door_line_extension_ = node->declare_or_get_parameter(
    getFullName("door_line_extension"), 0.1);

  const std::string resolved_topic = joinWithParentNamespace(semantic_map_topic_);

  rclcpp::QoS qos(rclcpp::KeepLast(1));
  qos.reliable();
  qos.transient_local();

  semantic_map_sub_ = node->create_subscription<arips_semantic_map_msgs::msg::SemanticMap>(
    resolved_topic,
    std::bind(&SemanticDoorLayer::semanticMapCallback, this, std::placeholders::_1),
    qos,
    callback_group_);

  current_ = true;

  RCLCPP_INFO(
    logger_,
    "SemanticDoorLayer '%s' initialized (enabled=%s, topic='%s', transform_tolerance=%.3f, "
    "door_thickness=%.3f, door_line_extension=%.3f)",
    name_.c_str(),
    enabled_ ? "true" : "false",
    resolved_topic.c_str(),
    transform_tolerance_,
    door_thickness_,
    door_line_extension_);
}

void SemanticDoorLayer::semanticMapCallback(
  const arips_semantic_map_msgs::msg::SemanticMap::ConstSharedPtr & msg)
{
  setSemanticMap(msg);
  if (msg) {
    RCLCPP_INFO(
      logger_,
      "SemanticDoorLayer '%s' received SemanticMap in frame '%s' with %zu door(s)",
      name_.c_str(),
      msg->header.frame_id.c_str(),
      msg->doors.size());
  }
}

void SemanticDoorLayer::setSemanticMap(
  const arips_semantic_map_msgs::msg::SemanticMap::ConstSharedPtr & msg)
{
  std::lock_guard<std::mutex> lock(mutex_);
  semantic_map_ = msg;
}

void SemanticDoorLayer::reset()
{
  // Intentionally do NOT discard semantic_map_: semantic door obstacles must remain
  // lethal across ClearEntireCostmap recovery calls.
  current_ = true;
}

void SemanticDoorLayer::updateBounds(
  double /*robot_x*/, double /*robot_y*/, double /*robot_yaw*/,
  double * min_x, double * min_y,
  double * max_x, double * max_y)
{
  if (!enabled_) {
    transformed_doors_.clear();
    if (has_prev_bounds_) {
      *min_x = std::min(*min_x, prev_min_x_);
      *min_y = std::min(*min_y, prev_min_y_);
      *max_x = std::max(*max_x, prev_max_x_);
      *max_y = std::max(*max_y, prev_max_y_);
      has_prev_bounds_ = false;
    }
    return;
  }

  arips_semantic_map_msgs::msg::SemanticMap::ConstSharedPtr map_snapshot;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    map_snapshot = semantic_map_;
  }

  if (!map_snapshot || map_snapshot->doors.empty()) {
    transformed_doors_.clear();
    if (has_prev_bounds_) {
      *min_x = std::min(*min_x, prev_min_x_);
      *min_y = std::min(*min_y, prev_min_y_);
      *max_x = std::max(*max_x, prev_max_x_);
      *max_y = std::max(*max_y, prev_max_y_);
      has_prev_bounds_ = false;
    }
    return;
  }

  const std::string target_frame = layered_costmap_->getGlobalFrameID();
  const std::string & source_frame = map_snapshot->header.frame_id;
  const bool need_transform = !source_frame.empty() && source_frame != target_frame;

  geometry_msgs::msg::TransformStamped transform;
  if (need_transform) {
    if (!tf_) {
      if (clock_) {
        RCLCPP_WARN_THROTTLE(
          logger_, *clock_, 5000,
          "SemanticDoorLayer '%s': TF buffer is null; cannot transform doors from '%s' to '%s'",
          name_.c_str(), source_frame.c_str(), target_frame.c_str());
      }
      transformed_doors_.clear();
      return;
    }
    try {
      transform = tf_->lookupTransform(
        target_frame,
        source_frame,
        tf2::TimePointZero,
        tf2::durationFromSec(transform_tolerance_));
    } catch (const tf2::TransformException & ex) {
      if (clock_) {
        RCLCPP_WARN_THROTTLE(
          logger_, *clock_, 5000,
          "SemanticDoorLayer '%s': failed to transform doors from '%s' to '%s': %s",
          name_.c_str(), source_frame.c_str(), target_frame.c_str(), ex.what());
      }
      transformed_doors_.clear();
      return;
    }
  }

  transformed_doors_.clear();
  transformed_doors_.reserve(map_snapshot->doors.size());

  double cur_min_x = std::numeric_limits<double>::max();
  double cur_min_y = std::numeric_limits<double>::max();
  double cur_max_x = std::numeric_limits<double>::lowest();
  double cur_max_y = std::numeric_limits<double>::lowest();

  for (const auto & door : map_snapshot->doors) {
    if (!std::isfinite(door.pivot.x) || !std::isfinite(door.pivot.y) ||
      !std::isfinite(door.extent.x) || !std::isfinite(door.extent.y))
    {
      continue;
    }

    DoorSegment seg{door.pivot.x, door.pivot.y, door.extent.x, door.extent.y};
    if (need_transform) {
      geometry_msgs::msg::Point p0_in;
      p0_in.x = door.pivot.x;
      p0_in.y = door.pivot.y;
      p0_in.z = 0.0;
      geometry_msgs::msg::Point p1_in;
      p1_in.x = door.extent.x;
      p1_in.y = door.extent.y;
      p1_in.z = 0.0;

      geometry_msgs::msg::Point p0_out;
      geometry_msgs::msg::Point p1_out;
      tf2::doTransform(p0_in, p0_out, transform);
      tf2::doTransform(p1_in, p1_out, transform);

      seg.x0 = p0_out.x;
      seg.y0 = p0_out.y;
      seg.x1 = p1_out.x;
      seg.y1 = p1_out.y;
    }

    const double length = std::hypot(seg.x1 - seg.x0, seg.y1 - seg.y0);
    if (length > 0.0) {
      const double dx = door_line_extension_ * (seg.x1 - seg.x0) / length;
      const double dy = door_line_extension_ * (seg.y1 - seg.y0) / length;
      seg.x0 -= dx;
      seg.y0 -= dy;
      seg.x1 += dx;
      seg.y1 += dy;
    }

    transformed_doors_.push_back(seg);
    cur_min_x = std::min({cur_min_x, seg.x0, seg.x1});
    cur_min_y = std::min({cur_min_y, seg.y0, seg.y1});
    cur_max_x = std::max({cur_max_x, seg.x0, seg.x1});
    cur_max_y = std::max({cur_max_y, seg.y0, seg.y1});
  }

  if (transformed_doors_.empty()) {
    if (has_prev_bounds_) {
      *min_x = std::min(*min_x, prev_min_x_);
      *min_y = std::min(*min_y, prev_min_y_);
      *max_x = std::max(*max_x, prev_max_x_);
      *max_y = std::max(*max_y, prev_max_y_);
      has_prev_bounds_ = false;
    }
    return;
  }

  double pad = std::max(0.0, 0.5 * door_thickness_);
  if (auto * costmap = layered_costmap_->getCostmap()) {
    pad += costmap->getResolution();
  }
  cur_min_x -= pad;
  cur_min_y -= pad;
  cur_max_x += pad;
  cur_max_y += pad;

  if (has_prev_bounds_) {
    *min_x = std::min(*min_x, prev_min_x_);
    *min_y = std::min(*min_y, prev_min_y_);
    *max_x = std::max(*max_x, prev_max_x_);
    *max_y = std::max(*max_y, prev_max_y_);
  }

  *min_x = std::min(*min_x, cur_min_x);
  *min_y = std::min(*min_y, cur_min_y);
  *max_x = std::max(*max_x, cur_max_x);
  *max_y = std::max(*max_y, cur_max_y);

  prev_min_x_ = cur_min_x;
  prev_min_y_ = cur_min_y;
  prev_max_x_ = cur_max_x;
  prev_max_y_ = cur_max_y;
  has_prev_bounds_ = true;
}

void SemanticDoorLayer::updateCosts(
  nav2_costmap_2d::Costmap2D & master_grid,
  int min_i, int min_j, int max_i, int max_j)
{
  if (!enabled_ || transformed_doors_.empty()) {
    return;
  }

  for (const auto & seg : transformed_doors_) {
    rasterize_segment_to_costmap(
      master_grid,
      seg.x0, seg.y0,
      seg.x1, seg.y1,
      min_i, min_j,
      max_i, max_j,
      door_thickness_,
      nav2_costmap_2d::LETHAL_OBSTACLE);
  }
}

}  // namespace arips_nav2_costmap_plugins

PLUGINLIB_EXPORT_CLASS(
  arips_nav2_costmap_plugins::SemanticDoorLayer,
  nav2_costmap_2d::Layer)
