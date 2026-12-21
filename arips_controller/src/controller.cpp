#include "collision.hpp"
#include "parameters.hpp"
#include "indicator.hpp"

#include <arips_controller_msgs/msg/controller_diagnostics.hpp>
#include <chrono>
#include <functional>
#include <mutex>
#include <nav2_core/controller.hpp>
#include <nav2_core/controller_exceptions.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <tf2/utils.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

namespace arips_controller
{
using Diagnostics = arips_controller_msgs::msg::ControllerDiagnostics;
using Odom = nav_msgs::msg::Odometry;
using Steady = std::chrono::steady_clock;

static double elapsedMs(Steady::time_point start, Steady::time_point end = Steady::now())
{
  return std::chrono::duration<double, std::milli>(end - start).count();
}

struct ScopedTimer
{
  double & total;
  Steady::time_point start = Steady::now();
  ~ScopedTimer() {total += elapsedMs(start);}
};
using Path = nav_msgs::msg::Path;
using Command = geometry_msgs::msg::TwistStamped;

class Controller : public nav2_core::Controller
{
  nav2::TransformBuffer::SharedPtr tf_;
  rclcpp::Clock::SharedPtr clock_;
  nav2::Subscription<Odom>::SharedPtr subscription_;
  nav2::Publisher<Markers>::SharedPtr markers_, collisions_;
  nav2::Publisher<Diagnostics>::SharedPtr diagnostics_;
  std::shared_ptr<Parameters> parameters_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr validate_callback_;
  rclcpp::node_interfaces::PostSetParametersCallbackHandle::SharedPtr update_callback_;
  std::mutex mutex_;
  Odom::ConstSharedPtr odom_;
  std::string frame_, base_;
  Tracker tracker_;
  std::optional<Steady::time_point> previous_start_;
  rclcpp::Logger logger_ = rclcpp::get_logger("arips_controller");
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_;
  nav2::Publisher<Path>::SharedPtr lookahead_points_, forward_sim_path_;

public:
  void configure(
    const nav2::LifecycleNode::WeakPtr & parent, std::string name,
    nav2::TransformBuffer::SharedPtr tf,
    std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap) override
  {
    auto node = parent.lock();
    logger_ = node->get_logger().get_child(name);
    clock_ = node->get_clock();
    costmap_ = costmap;
    base_ = costmap->getBaseFrameID();
    tf_ = tf;
    parameters_ = std::make_shared<Parameters>(name);
    std::vector<rclcpp::Parameter> initial;
    Settings defaults;
    defaults.visit(name + ".", [&](const std::string & key, auto value) {
        initial.emplace_back(key, node->declare_or_get_parameter(key, value));
      });
    const auto error = parameters_->update(initial, true);
    if (!error.empty()) {
      throw nav2_core::ControllerException(error);
    }
    validate_callback_ = node->add_on_set_parameters_callback(
      [params = parameters_](const std::vector<rclcpp::Parameter> & changes) {
        rcl_interfaces::msg::SetParametersResult result;
        result.reason = params->update(changes, false);
        result.successful = result.reason.empty();
        return result;
      });
    update_callback_ = node->add_post_set_parameters_callback(
      [params = parameters_](const std::vector<rclcpp::Parameter> & changes) {
        params->update(changes, true);
      });
    forward_sim_path_ = node->create_publisher<Path>("arips_controller/foward_sim_path");
    lookahead_points_ = node->create_publisher<Path>("arips_controller/lookahead_points");
    markers_ = node->create_publisher<Markers>("arips_controller/wheel_markers");
    collisions_ = node->create_publisher<Markers>("arips_controller/collision_markers");
    diagnostics_ = node->create_publisher<Diagnostics>("arips_controller/diagnostics");
    subscription_ = node->create_subscription<Odom>(
      "odom", [this](Odom::ConstSharedPtr msg) {
        std::lock_guard lock(mutex_);
        odom_ = msg;
      }, rclcpp::SensorDataQoS().keep_last(1));
  }

  void activate() override
  {
    diagnostics_->on_activate();
    markers_->on_activate();
    collisions_->on_activate();
    lookahead_points_->on_activate();
    forward_sim_path_->on_activate();
  }

  void deactivate() override
  {
    diagnostics_->on_deactivate();
    markers_->on_deactivate();
    collisions_->on_deactivate();
    lookahead_points_->on_deactivate();
    forward_sim_path_->on_deactivate();
    reset();
  }

  void cleanup() override
  {
    validate_callback_.reset();
    update_callback_.reset();
    parameters_.reset();
    diagnostics_.reset();
    subscription_.reset();
    markers_.reset();
    collisions_.reset();
    lookahead_points_.reset();
    forward_sim_path_.reset();
    costmap_.reset();
    tf_.reset();
    std::lock_guard lock(mutex_);
    odom_.reset();
  }

  void reset() override
  {
    previous_start_.reset();
    tracker_ = Tracker();
    frame_.clear();
  }

  void setSpeedLimit(const double & value, const bool & percentage) override
  {
    parameters_->setSpeedLimit(value, percentage);
  }

  void newPathReceived(const Path & path) override
  {
    frame_ = path.header.frame_id;
    std::vector<Pose> poses;
    for (const auto & p : path.poses) {
      poses.push_back({p.pose.position.x, p.pose.position.y, tf2::getYaw(p.pose.orientation)});
    }
    tracker_ = Tracker(poses);
  }

  Command computeVelocityCommands(
    const geometry_msgs::msg::PoseStamped &, const geometry_msgs::msg::Twist &,
    nav2_core::GoalChecker *, const Path &, const geometry_msgs::msg::PoseStamped &) override
  {
    const auto start = Steady::now();
    Diagnostics diagnostics;
    if (previous_start_) {
      diagnostics.cycle_interval_ms = elapsedMs(*previous_start_, start);
    }
    previous_start_ = start;
    const auto settings = parameters_->snapshot();
    const auto now = clock_->now();
    auto finish = [&](Velocity velocity, const RolloutResult * control = nullptr) {
        return command(velocity, now, settings, control, diagnostics, start);
      };
    const auto control_time = now + rclcpp::Duration::from_seconds(settings.latency);
    Odom::ConstSharedPtr odom;
    {
      std::lock_guard lock(mutex_);
      odom = odom_;
    }
    auto stale = [&](const auto & stamp) {
        return std::abs((now - rclcpp::Time(stamp)).seconds()) > settings.timeout;
      };
    if (frame_.empty()) {
      return finish({0, 0, "no_plan"});
    }
    if (!odom || stale(odom->header.stamp)) {
      return finish({0, 0, "odom_unavailable"});
    }
    geometry_msgs::msg::TransformStamped tf;
    try {
      ScopedTimer timer{diagnostics.tf_duration_ms};
      tf = tf_->lookupTransform(frame_, base_, tf2::TimePointZero);
    } catch (const tf2::TransformException &) {
      return finish({0, 0, "tf_unavailable"});
    }
    if (stale(tf.header.stamp)) {
      return finish({0, 0, "tf_unavailable"});
    }
    const auto & t = tf.transform;
    const auto & twist = odom->twist.twist;
    const Pose control_current_pose = predict(
      {t.translation.x, t.translation.y, tf2::getYaw(t.rotation)},
      {twist.linear.x, twist.angular.z}, (control_time - rclcpp::Time(tf.header.stamp)).seconds());
    Pose local_from_plan{};
    const auto local_frame = costmap_->getGlobalFrameID();
    if (frame_ != local_frame) {
      try {
        ScopedTimer timer{diagnostics.tf_duration_ms};
        const auto local = tf_->lookupTransform(
          local_frame, frame_, rclcpp::Time(tf.header.stamp), rclcpp::Duration::from_seconds(0));
        const auto & tr = local.transform;
        local_from_plan = {tr.translation.x, tr.translation.y, tf2::getYaw(tr.rotation)};
      } catch (const tf2::TransformException & ex) {
        finish({0, 0, "tf_unavailable"});
        throw nav2_core::ControllerTFError(ex.what());
      }
    }
    auto & map = *costmap_->getCostmap();
    const auto footprint = costmap_->getRobotFootprint();
    RolloutResult control;
    FootprintCheck check(map, footprint, local_from_plan);
    double resolution;
    {
      const auto wait_start = Steady::now();
      std::lock_guard lock(*map.getMutex());
      diagnostics.costmap_lock_wait_ms = elapsedMs(wait_start);
      ScopedTimer timer{diagnostics.simulation_duration_ms};
      resolution = map.getResolution();
      control = settings.rollout.select(
        tracker_, control_current_pose, settings.limits, std::ref(check),
        [&](Pose pose) {return check.aboveThreshold(pose, settings.close_threshold);});
    }
    control.stopping_distance = stoppingDistance(twist.linear.x, settings.limits);
    {
      ScopedTimer timer{diagnostics.publish_duration_ms};
      if (!check.contacts.empty() || control.velocity) {
        publishCollisions(check.contacts, local_frame, now, resolution);
      }
      lookahead_points_->publish(makePath(control.targets, now));
      forward_sim_path_->publish(makePath(control.trajectory, now));
    }
    if (!control.velocity) {
      finish({0, 0, "collision"}, &control);
      throw nav2_core::NoValidControl("No collision-free lookahead for the robot footprint");
    }
    return finish(*control.velocity, &control);
  }

private:
  Path makePath(const std::vector<Pose> & poses, rclcpp::Time now) const
  {
    Path path;
    path.header.stamp = now;
    path.header.frame_id = frame_;
    path.poses.reserve(poses.size());
    for (const auto & pose : poses) {
      auto & msg = path.poses.emplace_back();
      msg.header = path.header;
      msg.pose.position.x = pose.x;
      msg.pose.position.y = pose.y;
      msg.pose.orientation.z = std::sin(pose.yaw / 2);
      msg.pose.orientation.w = std::cos(pose.yaw / 2);
    }
    return path;
  }

  void publishCollisions(
    std::vector<CollisionContact> & contacts, const std::string & frame,
    rclcpp::Time now, double resolution)
  {
    Markers array;
    Marker marker;
    marker.header.frame_id = frame;
    marker.header.stamp = now;
    marker.pose.orientation.w = 1;
    // Keep the last hits through failures and idle periods. Retry IDs update in place.
    if (contacts.empty()) {
      marker.action = Marker::DELETEALL;
      array.markers.push_back(marker);
      collisions_->publish(array);
      return;
    }
    marker.action = Marker::ADD;
    marker.color.r = marker.color.a = 1;
    for (auto & hit : contacts) {
      auto add = [&](const char * ns, auto & points, float green, bool outline = false) {
          if (points.empty()) {
            return;
          }
          marker.ns = ns;
          marker.type = outline ? Marker::LINE_STRIP : Marker::CUBE_LIST;
          marker.scale.x = outline ? 0.012 : resolution;
          marker.scale.y = resolution;
          marker.scale.z = 0.015;
          marker.pose.position.z = outline ? 0.045 : 0.025;
          marker.color.g = green;
          marker.points = std::move(points);
          if (outline) {
            marker.points.push_back(marker.points.front());
          }
          array.markers.push_back(marker);
        };
      add("footprint", hit.outline, 0.5f, true);
      add("lethal", hit.lethal, 0.0f);
      add("unknown", hit.unknown, 1.0f);
      ++marker.id;
    }
    collisions_->publish(array);
  }

  Command command(
    Velocity velocity, rclcpp::Time now, const Settings & settings,
    const RolloutResult * control, Diagnostics & msg, Steady::time_point cycle_start)
  {
    Command cmd;
    cmd.header.stamp = now;
    cmd.header.frame_id = base_;
    cmd.twist.linear.x = velocity.v;
    cmd.twist.angular.z = velocity.w;
    {
      ScopedTimer timer{msg.publish_duration_ms};
      markers_->publish(wheelIndicators(cmd.header, velocity, settings.width, settings.indicator_time));
    }
    if (settings.diagnostics) {
      msg.header = cmd.header;
      msg.linear_velocity = velocity.v;
      msg.angular_velocity = velocity.w;
      msg.centrifugal_acceleration = std::abs(velocity.v * velocity.w);
      msg.linear_velocity_limiter = velocity.limiter;
      if (control) {
        msg.command_valid = control->velocity.has_value();
        msg.collision_proximity = control->proximity;
        msg.close_lookahead_active = control->close_lookahead_active;
        msg.lookahead_distance = control->lookahead;
        msg.segment_remaining = control->segment_remaining;
        msg.stopping_distance = control->stopping_distance;
        msg.simulation_samples = control->trajectory.size();
        if (!control->targets.empty()) {
          msg.collision_retries = control->targets.size() - 1;
          const auto & start = control->trajectory.front();
          const auto & target = control->targets.back();
          msg.target_distance = std::hypot(target.x - start.x, target.y - start.y);
        }
      }
      msg.controller_duration_ms = elapsedMs(cycle_start);
      diagnostics_->publish(msg);
      const double total = elapsedMs(cycle_start);
      const double budget = settings.rollout.period * 1000;
      // Normal scheduling jitter can push the interval just above one period.
      if (total > budget || msg.cycle_interval_ms > 1.5 * budget) {
        RCLCPP_WARN(logger_,
          "Control timing (ms) interval=%.2f plugin=%.2f tf=%.2f costmap_wait=%.2f "
          "simulation=%.2f publish=%.2f diagnostics_send=%.2f budget=%.2f",
          msg.cycle_interval_ms, total, msg.tf_duration_ms, msg.costmap_lock_wait_ms,
          msg.simulation_duration_ms, msg.publish_duration_ms,
          total - msg.controller_duration_ms, budget);
      }
    }
    return cmd;
  }
};
}  // namespace arips_controller

PLUGINLIB_EXPORT_CLASS(arips_controller::Controller, nav2_core::Controller)
