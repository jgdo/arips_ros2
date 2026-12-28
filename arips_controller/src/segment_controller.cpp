#include "arc_preview.hpp"
#include "collision.hpp"
#include "control_costmap.hpp"
#include "parameters.hpp"
#include "segment_queue.hpp"

#include <arips_base_msgs/msg/geo_segment.hpp>
#include <arips_base_msgs/msg/geo_segment_progress.hpp>
#include <arips_controller_msgs/msg/segment_diagnostics.hpp>
#include <chrono>
#include <nav2_ros_common/node_thread.hpp>
#include <nav2_msgs/action/follow_path.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/u_int32.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <tf2/utils.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

namespace arips_controller
{
using Action = nav2_msgs::action::FollowPath;
using Goal = rclcpp_action::ServerGoalHandle<Action>;
using Result = Action::Result;
using Command = arips_base_msgs::msg::GeoSegment;
using Progress = arips_base_msgs::msg::GeoSegmentProgress;
using Scan = sensor_msgs::msg::LaserScan;
using Odom = nav_msgs::msg::Odometry;
using Twist = geometry_msgs::msg::TwistStamped;
using State = std_msgs::msg::Bool;
using Steps = std_msgs::msg::UInt32;
using Pause = std_srvs::srv::SetBool;
using Return = nav2::CallbackReturn;
using SegmentDiagnostics = arips_controller_msgs::msg::SegmentDiagnostics;

class Server : public nav2::LifecycleNode
{
  using Preview = visualization_msgs::msg::MarkerArray;
  using Path = nav_msgs::msg::Path;
  nav2::Publisher<Preview>::SharedPtr preview_;
  nav2::Subscription<Path>::SharedPtr path_sub_;
  std::optional<FittedTracker> idle_tracker_;
  size_t displayed_ = 0;
  Settings config_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr timing_callback_;
  std::shared_ptr<SegmentCostmap> map_;
  std::unique_ptr<nav2::NodeThread> thread_;
  nav2::Publisher<Command>::SharedPtr commands_;
  nav2::Publisher<SegmentDiagnostics>::SharedPtr diagnostics_;
  nav2::Publisher<State>::SharedPtr state_;
  SegmentCostmap::RefreshStats refresh_stats_;
  std::string brake_reason_;
  struct Refit
  {
    std::string reason;
    double xy = 0, yaw = 0, goal = 0;
  } refit_;
  nav2::Subscription<Scan>::SharedPtr scan_sub_;
  std::optional<rclcpp::Time> last_scan_;
  nav2::Subscription<Odom>::SharedPtr odom_sub_;
  nav2::Subscription<Progress>::SharedPtr progress_sub_;
  nav2::Subscription<Twist>::SharedPtr twist_sub_;
  nav2::Subscription<Steps>::SharedPtr step_sub_;
  rclcpp::Service<Pause>::SharedPtr pause_;
  rclcpp_action::Server<Action>::SharedPtr action_;
  rclcpp::TimerBase::SharedPtr timer_;
  std::optional<Steady::time_point> previous_cycle_;
  std::shared_ptr<Goal> goal_;
  Odom::ConstSharedPtr odom_, latest_;
  Progress::ConstSharedPtr progress_, report_;
  SegmentQueue queue_;
  FittedTracker tracker_;
  std::string frame_;
  Pose endpoint_{};
  bool use_fused_pose_ = false;
  bool active_ = false, paused_ = false, pausing_ = false, replacing_ = false;
  bool started_ = false, draining_ = false;
  std::optional<uint32_t> steps_;
  int32_t next_ = 1;
  double wait_until_ = 0, blocked_since_ = 0;

public:
  Server() : LifecycleNode("segment_controller")
  {
    timing_callback_ = add_on_set_parameters_callback(
      [this](const std::vector<rclcpp::Parameter> & changes) {
        rcl_interfaces::msg::SetParametersResult result;
        for (const auto & param : changes) {
          if (active_ && param.get_name().starts_with("FollowPath.") &&
            param.get_name() != "FollowPath.enable_diagnostics" &&
            param.get_name() != "FollowPath.queue_time" && param.get_name() != "FollowPath.lead_time")
          {
            result.reason = "Segment motion limits are read at configuration time";
            return result;
          }
          if (param.get_name() == "FollowPath.queue_time") {
            constexpr double max_queue_time = SegmentQueue::capacity * arc_time;
            const double value = param.as_double();
            if (!(value > 0 && value <= max_queue_time)) {
              result.reason = "FollowPath.queue_time must be in (0, 5] seconds";
              return result;
            }
          } else if (param.get_name() == "FollowPath.lead_time") {
            const double value = param.as_double();
            if (!std::isfinite(value) || value < 0) {
              result.reason = "FollowPath.lead_time must be finite and >= 0 seconds";
              return result;
            }
          }
        }
        result.successful = true;
        return result;
      });
    declare_or_get_parameter("FollowPath.queue_time", 1.0);
    declare_or_get_parameter("FollowPath.lead_time", 0.1);
  }

  Return on_configure(const rclcpp_lifecycle::State &) override
  {
    Parameters params("FollowPath");
    std::vector<rclcpp::Parameter> values;
    config_.visit("FollowPath.", [&](const std::string & key, auto value) {
      values.emplace_back(key, declare_or_get_parameter(key, value));
    });
    const auto error = params.update(values, true);
    if (!error.empty()) {
      RCLCPP_ERROR(get_logger(), "%s", error.c_str());
      return Return::FAILURE;
    }
    use_fused_pose_ = declare_or_get_parameter("use_fused_pose", false);
    config_ = params.snapshot();
    auto & limits = config_.limits;
    limits.slowdown_distance = declare_or_get_parameter(
      "FollowPath.goal_slowdown_distance", limits.slowdown_distance);
    limits.approach_speed = declare_or_get_parameter(
      "FollowPath.goal_approach_speed", limits.approach_speed);
    limits.approach_rotation = declare_or_get_parameter(
      "FollowPath.goal_approach_rot_vel", limits.approach_rotation);
    if (!std::isfinite(limits.slowdown_distance) ||
      limits.slowdown_distance <= limits.goal_crawl_distance ||
      !std::isfinite(limits.approach_speed) || limits.approach_speed <= 0 ||
      !std::isfinite(limits.approach_rotation) || limits.approach_rotation <= 0)
    {
      RCLCPP_ERROR(get_logger(), "Expected finite positive approach limits and slowdown distance "
        "greater than goal_crawl_distance");
      return Return::FAILURE;
    }
    RCLCPP_INFO(get_logger(), "GeoSegment cruise %.3f m/s, approach at %.3f m, "
      "last %.3f m at up to %.3f m/s and %.3f rad/s",
      limits.speed, limits.slowdown_distance, limits.goal_crawl_distance,
      std::min(limits.speed, limits.approach_speed),
      std::min(limits.rotation, limits.approach_rotation));
    limits.goal_xy = declare_or_get_parameter("FollowPath.goal_xy_tolerance", limits.goal_xy);
    limits.orientation_entry = declare_or_get_parameter(
      "FollowPath.orientation_entry_distance", limits.orientation_entry);
    limits.goal_yaw = declare_or_get_parameter("FollowPath.goal_yaw_tolerance", limits.goal_yaw);
    limits.refit_xy = declare_or_get_parameter("FollowPath.refit_xy_threshold", limits.refit_xy);
    limits.refit_yaw = declare_or_get_parameter("FollowPath.refit_yaw_threshold", limits.refit_yaw);
    limits.max_deviation = declare_or_get_parameter("FollowPath.max_deviation", limits.max_deviation);
    if (!std::isfinite(limits.goal_xy) || limits.goal_xy <= 0 ||
      !std::isfinite(limits.orientation_entry) || limits.orientation_entry <= 0 ||
      !std::isfinite(limits.goal_yaw) || limits.goal_yaw <= 0 ||
      !std::isfinite(limits.refit_xy) || limits.refit_xy <= 0 ||
      !std::isfinite(limits.refit_yaw) || limits.refit_yaw <= 0 ||
      !std::isfinite(limits.max_deviation) || limits.max_deviation <= 0)
    {
      RCLCPP_ERROR(get_logger(),
        "Goal tolerances, refit thresholds, orientation entry and max deviation must be finite and positive");
      return Return::FAILURE;
    }
    // Keep the child lifecycle node alive across cleanup/reconfigure, like
    // Nav2's planner server. Cleanup releases the layers, not the node.
    if (!map_) {
      map_ = std::make_shared<SegmentCostmap>(
        "local_costmap", get_namespace(), get_parameter("use_sim_time").as_bool());
    }
    map_->configure();
    thread_ = std::make_unique<nav2::NodeThread>(map_);
    preview_ = create_publisher<Preview>("arips_controller/arc_preview", rclcpp::QoS(1));
    path_sub_ = create_subscription<Path>("planned_path", [this](Path::ConstSharedPtr path) {
      if (goal_) {return;}
      idle_tracker_.reset();
      auto points = pathPoints(*path);
      if (points.empty() || path->header.frame_id.empty()) {return;}
      frame_ = path->header.frame_id;
      idle_tracker_.emplace(points);
    }, rclcpp::QoS(1).transient_local());
    commands_ = create_publisher<Command>("gseg", rclcpp::QoS(SegmentQueue::capacity));
    diagnostics_ = create_publisher<SegmentDiagnostics>(
      "arips_controller/segment_diagnostics", rclcpp::QoS(1));
    state_ = create_publisher<State>("arips_controller/paused", rclcpp::QoS(1).transient_local());
    refresh_stats_ = {};
    brake_reason_.clear();
    last_scan_.reset();
    scan_sub_ = create_subscription<Scan>("/dscan", [this](Scan::ConstSharedPtr msg) {
      last_scan_.emplace(msg->header.stamp);
    }, rclcpp::SensorDataQoS().keep_last(1));
    odom_sub_ = create_subscription<Odom>("odom", [this](Odom::ConstSharedPtr msg) {
      latest_ = msg;
      synchronize();
    });
    progress_sub_ = create_subscription<Progress>("gseg_progress", [this](Progress::ConstSharedPtr msg) {
      report_ = msg;
      synchronize();
    });
    twist_sub_ = create_subscription<Twist>("cmd_vel", [this](Twist::ConstSharedPtr) {
      if (goal_ && !paused_) {
        finish(Result::FAILED_TO_MAKE_PROGRESS, "cmd_vel takeover");
      }
    }, rclcpp::SensorDataQoS());
    step_sub_ = create_subscription<Steps>("arips_controller/step", [this](Steps::ConstSharedPtr msg) {
      if (goal_ && paused_ && msg->data) {
        steps_ = msg->data;
        setPaused(false);
      }
    });
    pause_ = rclcpp_lifecycle::LifecycleNode::create_service<Pause>("arips_controller/set_paused",
      [this](Pause::Request::SharedPtr req, Pause::Response::SharedPtr res) {
        res->success = active_ && (req->data || !pausing_);
        if (!res->success) {return;}
        if (req->data && !paused_ && !pausing_) {
          requestPause();
        } else if (!req->data) {
          steps_.reset();
          setPaused(false);
        }
      });
    action_ = rclcpp_action::create_server<Action>(this, "follow_path",
      [this](const auto &, auto) {
        return active_ ? rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE :
               rclcpp_action::GoalResponse::REJECT;
      },
      [](auto) {return rclcpp_action::CancelResponse::ACCEPT;},
      [this](std::shared_ptr<Goal> goal) {accept(goal);});
    return Return::SUCCESS;
  }

  Return on_activate(const rclcpp_lifecycle::State &) override
  {
    map_->activate();
    preview_->on_activate();
    commands_->on_activate();
    diagnostics_->on_activate();
    state_->on_activate();
    active_ = true;
    setPaused(false);
    timer_ = create_timer(std::chrono::duration<double>(1 / config_.frequency), [this] {
      tick();
    });
    createBond();
    return Return::SUCCESS;
  }

  Return on_deactivate(const rclcpp_lifecycle::State &) override
  {
    active_ = false;
    timer_.reset();
    previous_cycle_.reset();
    if (goal_) {
      brake("deactivated");
      finish(Result::UNKNOWN, "deactivated");
    }
    idle_tracker_.reset();
    clearPreview();
    preview_->on_deactivate();
    commands_->on_deactivate();
    diagnostics_->on_deactivate();
    state_->on_deactivate();
    map_->deactivate();
    destroyBond();
    return Return::SUCCESS;
  }

  Return on_cleanup(const rclcpp_lifecycle::State &) override
  {
    action_.reset();
    pause_.reset();
    step_sub_.reset();
    twist_sub_.reset();
    progress_sub_.reset();
    scan_sub_.reset();
    odom_sub_.reset();
    state_.reset();
    path_sub_.reset();
    preview_.reset();
    commands_.reset();
    diagnostics_.reset();
    map_->cleanup();
    thread_.reset();
    return Return::SUCCESS;
  }

private:
  void synchronize()
  {
    if (latest_ && report_ && latest_->header.stamp == report_->header.stamp) {
      odom_ = latest_;
      progress_ = report_;
    }
  }

  void setPaused(bool value)
  {
    paused_ = value;
    pausing_ = false;
    State msg;
    msg.data = value;
    state_->publish(msg);
  }

  void finish(uint16_t code, const char * reason)
  {
    auto result = std::make_shared<Result>();
    result->error_code = code;
    result->error_msg = reason;
    if (goal_->is_canceling()) {
      goal_->canceled(result);
    } else if (code) {
      goal_->abort(result);
    } else {
      goal_->succeed(result);
    }
    RCLCPP_INFO(get_logger(), "FollowPath ended: %s", reason);
    goal_.reset();
    queue_.arcs.clear();
    steps_.reset();
    pausing_ = replacing_ = draining_ = started_ = false;
  }

  static std::vector<Pose> pathPoints(const Path & path)
  {
    std::vector<Pose> points;
    for (const auto & p : path.poses) {
      const auto & pos = p.pose.position;
      const double yaw = tf2::getYaw(p.pose.orientation);
      if ((!p.header.frame_id.empty() && p.header.frame_id != path.header.frame_id) ||
        !std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(yaw))
      {
        points.clear();
        break;
      }
      points.push_back({pos.x, pos.y, yaw});
    }
    return points;
  }

  void accept(std::shared_ptr<Goal> goal)
  {
    const auto & id = goal->get_goal()->controller_id;
    if (!id.empty() && id != "FollowPath") {
      auto error = std::make_shared<Result>();
      error->error_code = Result::INVALID_CONTROLLER;
      error->error_msg = "unknown controller: " + id;
      goal->abort(error);
      return;
    }
    if (goal_) {
      auto old = std::make_shared<Result>();
      old->error_msg = "preempted";
      if (goal_->is_canceling()) {goal_->canceled(old);} else {goal_->abort(old);}
    }
    goal_ = goal;
    brake_reason_.clear();
    refit_ = {};
    const auto & path = goal_->get_goal()->path;
    frame_ = path.header.frame_id;
    idle_tracker_.reset();
    auto points = pathPoints(path);
    if (points.empty() || frame_.empty()) {
      brake("invalid path");
      finish(Result::INVALID_PATH, "invalid path");
      return;
    }
    endpoint_ = points.back();
    tracker_ = FittedTracker(points);
    steps_.reset();
    draining_ = false;
    replacing_ = !queue_.arcs.empty();
    blocked_since_ = 0;
  }

  void send(Command cmd, const char * reason)
  {
    commands_->publish(cmd);
    RCLCPP_INFO(get_logger(), "%s id=%d after=%d cut=%.5f v=%.4f w=%.4f",
      reason, cmd.id, cmd.after_id, cmd.after_completion_fraction, cmd.linear, cmd.rot);
  }

  void brake(const char * reason)
  {
    send(Command{}, reason);
    brake_reason_ = reason;
    queue_.arcs.clear();
    tracker_.invalidate();
    wait_until_ = now().seconds() + config_.latency + 0.02;
    replacing_ = started_ = draining_ = false;
  }

  double speed() const
  {
    const auto & v = odom_->twist.twist;
    return peak({v.linear.x, v.angular.z}, config_.width);
  }

  double stamp() const {return rclcpp::Time(progress_->header.stamp).seconds();}

  // Retire only acknowledged arcs. A stale idle sample while the first
  // command is in flight must not trigger a duplicate batch.
  bool retire()
  {
    auto & arcs = queue_.arcs;
    if (arcs.empty()) {return progress_->id < 0 && speed() < 1e-4 && stamp() >= wait_until_;}
    if (progress_->id < 0) {
      if (!started_) {
        if (stamp() >= wait_until_) {
          brake("no segment acknowledgment");
          finish(Result::CONTROLLER_TIMED_OUT, "no segment acknowledgment");
        }
        return false;
      }
      if (speed() >= 1e-4) {return false;}
      if (!replacing_) {
        // An idle report can follow a lost batch. Never credit the entire
        // unacknowledged second of motion to the ordered path cursor.
        if (arcs.size() > 1 && !pausing_) {
          RCLCPP_WARN(get_logger(), "Drive idle before %zu queued successors", arcs.size() - 1);
          refit_ = {"unexpected drive idle"};
          tracker_ = arcs.front().cursor;
          tracker_.invalidate();
        } else {
          tracker_ = arcs.back().cursor;
        }
      }
      arcs.clear();
      replacing_ = started_ = draining_ = false;
      return true;
    }
    const auto it = std::find_if(arcs.begin(), arcs.end(),
      [this](const Arc & a) {return a.id == progress_->id;});
    if (it == arcs.end()) {
      brake("unrecognized feedback");
      return false;
    }
    if (!started_ || it != arcs.begin()) {
      RCLCPP_INFO(get_logger(), "executing id=%d", it->id);
    }
    started_ = true;
    arcs.erase(arcs.begin(), it);
    arcs.front().start = std::clamp<double>(progress_->progress_fraction, 0, arcs.front().end);
    if (!replacing_) {tracker_ = arcs.front().cursor;}
    return false;
  }

  void requestPause()
  {
    steps_.reset();
    pausing_ = true;
    if (!progress_) {return;}
    retire();
    if (queue_.arcs.empty()) {return;}
    const double age = std::max(0., now().seconds() - stamp());
    const double lead_time = get_parameter("FollowPath.lead_time").as_double();
    auto cut = queue_.cut(age, config_.width, lead_time, speed());
    if (started_ && !cut) {
      // The queue already ends within the pause window. Let its existing
      // stop profile finish while retaining the collision checks.
      return;
    }
    if (!started_ || !queue_.feasible(*cut, speed(), config_.width, age + config_.latency)) {
      brake("pause braking");
      return;
    }
    queue_.arcs.resize(cut->count);
    auto & last = queue_.arcs.back();
    last.end = cut->fraction;
    last.cursor.pauseAt(last.velocity);
    Command stop;
    stop.after_id = last.id;
    stop.after_completion_fraction = last.end;
    send(stop, "pause");
  }

  Pose transform(const std::string & target, const std::string & source)
  {
    const auto t = map_->getTfBuffer()->lookupTransform(target, source, tf2::TimePointZero);
    return {t.transform.translation.x, t.transform.translation.y, tf2::getYaw(t.transform.rotation)};
  }

  Pose currentPose()
  {
    const auto t = transform(frame_, odom_->header.frame_id);
    auto p = odom_->pose.pose;
    if (use_fused_pose_) {
      // The Due's wheel pose and the EKF have independent origins. Pair
      // progress with wheel feedback, but locate the base in the EKF frame.
      const auto base = map_->getTfBuffer()->lookupTransform(
        odom_->header.frame_id, odom_->child_frame_id, rclcpp::Time(odom_->header.stamp),
        rclcpp::Duration::from_seconds(0.04));
      p.position.x = base.transform.translation.x;
      p.position.y = base.transform.translation.y;
      p.orientation = base.transform.rotation;
    }
    const double c = std::cos(t.yaw), s = std::sin(t.yaw);
    return {t.x + c * p.position.x - s * p.position.y,
      t.y + s * p.position.x + c * p.position.y, t.yaw + tf2::getYaw(p.orientation)};
  }

  void clearPreview()
  {
    if (!displayed_) {return;}
    std_msgs::msg::Header header;
    header.frame_id = frame_;
    ArcPreview empty(header, {});
    empty.trim(displayed_);
    preview_->publish(empty.output);
  }

  void updatePreview()
  {
    if (!preview_->get_subscription_count()) {return;}
    if ((!goal_ && !idle_tracker_) || !progress_ || now().seconds() - stamp() > config_.timeout ||
      !map_->isCurrent() || (goal_ && blocked_since_))
    {
      clearPreview();
      return;
    }
    try {
      auto header = progress_->header;
      header.frame_id = frame_;
      ArcPreview picture(header, currentPose());
      for (const auto & a : queue_.arcs) {
        picture.append(a.velocity, a.duration(), a.id, a.id == progress_->id, false);
      }

      // Never advance the live tracker or reserve IDs for a speculative rollout.
      // During a pause the queue is empty and the next step starts at the latest pose.
      if (!replacing_ && !pausing_ && (!queue_.arcs.empty() || paused_ || idle_tracker_ ||
        progress_->id < 0))
      {
        auto cursor = idle_tracker_ ? *idle_tracker_ :
          (queue_.arcs.empty() ? tracker_ : queue_.arcs.back().cursor);
        const auto local = transform(map_->getGlobalFrameID(), frame_);
        const auto footprint = map_->getRobotFootprint();
        auto & map = *map_->getCostmap();
        const double horizon = std::min(1.5, config_.rollout.horizon);
        bool valid;
        {
          std::lock_guard lock(*map.getMutex());
          FootprintCheck check(map, footprint, local);
          valid = cursor.prepareSafe(picture.pose, config_.limits, config_.width, std::ref(check),
            queue_.arcs.empty() ? Velocity{} : queue_.arcs.back().velocity, horizon);
        }
        if (valid) {
          if (idle_tracker_) {*idle_tracker_ = cursor;}
          if (paused_ && goal_) {tracker_ = cursor;}
          picture.trace(cursor);
          auto id = next_;
          for (double t = 0; t < horizon - 1e-8 && !cursor.done(); t += arc_time) {
            picture.append(cursor.take(), std::min(arc_time, horizon - t), id++, false, true);
          }
        }
      }
      picture.trim(displayed_);
      if (!picture.output.markers.empty()) {preview_->publish(picture.output);}
    } catch (const tf2::TransformException &) {
      clearPreview();
    }
  }

  void blocked(const char * reason)
  {
    if (!queue_.arcs.empty()) {brake(reason);}
    if (!blocked_since_) {blocked_since_ = now().seconds();}
    if (goal_ && now().seconds() - blocked_since_ > 3) {
      finish(Result::PATIENCE_EXCEEDED, reason);
    }
  }

  void tick()
  {
    if (!get_parameter("FollowPath.enable_diagnostics").as_bool()) {
      previous_cycle_.reset();
      cycle();
      updatePreview();
      return;
    }

    const auto start = Steady::now();
    SegmentDiagnostics msg;
    msg.header.stamp = now();
    if (last_scan_) {
      msg.last_scan_age = (rclcpp::Time(msg.header.stamp) - *last_scan_).seconds();
    }
    map_->sampleLayers(msg);
    msg.state = cycle();
    const auto preview_start = Steady::now();
    updatePreview();
    const auto end = Steady::now();
    const auto ms = [](auto duration) {
        return std::chrono::duration<double, std::milli>(duration).count();
      };
    msg.cycle_interval_ms = previous_cycle_ ? ms(start - *previous_cycle_) : 0.;
    msg.controller_duration_ms = ms(preview_start - start);
    msg.preview_duration_ms = ms(end - preview_start);
    previous_cycle_ = start;

    msg.costmap_update_duration_ms = refresh_stats_.duration_ms;
    msg.costmap_refresh_count = refresh_stats_.count;
    msg.brake_reason = brake_reason_;
    msg.refit_reason = refit_.reason;
    msg.refit_xy_error = refit_.xy;
    msg.refit_yaw_error = refit_.yaw;
    msg.predicted_goal_error = refit_.goal;
    msg.queued_arcs = queue_.arcs.size();
    msg.queue_remaining = queue_.remaining();
    if (progress_ && now().seconds() - stamp() <= config_.timeout && !queue_.arcs.empty()) {
      const auto & arc = queue_.arcs.front();
      if (arc.id == progress_->id) {
        msg.executing_id = arc.id;
        msg.completion_fraction = arc.start;
        msg.linear_velocity = arc.velocity.v;
        msg.angular_velocity = arc.velocity.w;
        const auto limit = fit::envelope(config_.limits, arc.cursor.remaining(),
          arc.cursor.finalLeg());
        msg.approach_speed_limit = limit.v;
        msg.approach_rotation_limit = limit.w;
      }
    }
    diagnostics_->publish(msg);
  }

  const char * cycle()
  {
    if (goal_ && goal_->is_canceling()) {
      if (!paused_) {brake("cancel");}
      finish(Result::NONE, "cancel");
      return "Canceled";
    }
    if (paused_) {return "Paused";}
    if (!goal_ && !pausing_) {return "Idle";}
    if (!progress_ || now().seconds() - stamp() > config_.timeout) {
      blocked("stale progress");
      return "Stale progress";
    }
    const bool stopped = retire();
    if (stopped && pausing_) {
      setPaused(true);
      return "Paused";
    }
    if (!goal_) {return "Idle";}
    if (!map_->currentForControl(refresh_stats_)) {
      blocked("stale costmap");
      return "Stale costmap";
    }
    try {
      const auto pose = currentPose();
      const auto local = transform(map_->getGlobalFrameID(), frame_);
      const auto footprint = map_->getRobotFootprint();
      auto & map = *map_->getCostmap();
      std::unique_lock lock(*map.getMutex());
      FootprintCheck check(map, footprint, local);
      auto end = pose;
      if (!queue_.sweep(end, check, queue_.arcs.size())) {
        blocked("collision in sent queue");
        return "Collision in sent queue";
      }
      if (pausing_) {return "Pausing";}
      if (!stopped && queue_.arcs.empty()) {return "Waiting for drive";}
      if (tracker_.deviation(pose) > config_.limits.max_deviation + 1e-9) {
        brake("trajectory deviation exceeded");
        finish(Result::FAILED_TO_MAKE_PROGRESS, "trajectory deviation exceeded");
        return "Trajectory deviation exceeded";
      }
      // A late localization update must not start a new fit once the last
      // command has finished. An empty queue alone is not proof of arrival.
      if (stopped && queue_.arrived(tracker_, pose, endpoint_, config_.limits)) {
        finish(Result::NONE, "reached goal");
        return "Reached goal";
      }
      if (stopped && steps_ && !*steps_) {
        steps_.reset();
        setPaused(true);
        return "Paused";
      }
      plan(pose, end, check);
      if (blocked_since_) {return "Blocked";}
      if (!goal_) {return "Reached goal";}
      return tracker_.orienting() ? "Final orientation" : "Tracking";
    } catch (const tf2::TransformException & ex) {
      blocked(ex.what());
      return "Transform unavailable";
    }
  }

  void plan(Pose pose, Pose end, FootprintCheck & check);
};

void Server::plan(Pose pose, Pose end, FootprintCheck & check)
{
  const auto distance = std::hypot(endpoint_.x - pose.x, endpoint_.y - pose.y);
  auto feedback = std::make_shared<Action::Feedback>();
  auto & f = feedback->tracking_feedback;
  f.header.frame_id = frame_;
  f.header.stamp = progress_->header.stamp;
  f.robot_pose.header = f.header;
  f.robot_pose.pose.position.x = pose.x;
  f.robot_pose.pose.position.y = pose.y;
  f.robot_pose.pose.orientation.z = std::sin(pose.yaw / 2);
  f.robot_pose.pose.orientation.w = std::cos(pose.yaw / 2);
  f.distance_to_goal = distance;
  f.speed = std::abs(odom_->twist.twist.linear.x);
  f.remaining_path_length = tracker_.remaining();
  goal_->publish_feedback(feedback);

  double age = std::max(0., now().seconds() - stamp());
  auto & arcs = queue_.arcs;
  const double queue_time = get_parameter("FollowPath.queue_time").as_double();
  const double lead_time = get_parameter("FollowPath.lead_time").as_double();
  // Drain a safe committed approach before a close-range refit can insert
  // a pivot-drive-pivot for a millimetre-scale translation. Never complete
  // from a projected pose. retire() must first confirm standstill.
  if (!replacing_ && !arcs.empty()) {
    const auto & tail = arcs.back().cursor;
    if (!tail.orienting() && tail.atFinalApproach(end, config_.limits) &&
      !tail.reusable(end, config_.limits))
    {
      draining_ = true;
      return;
    }
  }
  // Prefer correcting at the next refill. Cut committed motion only for
  // a shift large enough to miss the position tolerance.
  const bool recover = started_ && !replacing_ && !steps_ && !arcs.empty() &&
    !arcs.back().cursor.orienting() &&
    arcs.back().cursor.offset(end) > std::min(config_.limits.goal_xy, config_.limits.max_deviation);
  if (draining_ && !recover) {return;}
  if (!arcs.empty() && (!started_ || (!replacing_ && !recover &&
    (arcs.size() >= SegmentQueue::capacity || queue_.remaining() - age >= queue_time))))
  {
    return;
  }
  if (!arcs.empty() && queue_.remaining() - age <= config_.latency) {
    // Even an append needs a live parent at receipt.
    draining_ = true;
    return;
  }
  // Prefer a boundary with braking room even if the new path turns sharply.
  // A short replacement may still be feasible with first-command credit.
  auto replacementCut = [&]() {
      auto cut = queue_.recoveryCut(age, config_.width, lead_time, speed(), config_.latency);
      if (!cut && replacing_) {return queue_.cut(age, config_.width, lead_time);}
      return cut;
    };
  std::optional<Cut> cut;
  if (replacing_ || recover) {
    cut = replacementCut();
    if (!cut || cut->count >= SegmentQueue::capacity) {
      draining_ = true;
      return;
    }
    end = pose;
    queue_.sweep(end, check, cut->count);
  }
  auto cursor = (arcs.empty() || replacing_) ? tracker_ :
    (cut ? arcs[cut->count - 1].cursor : arcs.back().cursor);
  // A drift correction can put the retained boundary inside tolerance even
  // when the original queue would overshoot. Stop there and recheck at rest.
  const bool stop_at_cut = recover && cursor.atFinalApproach(end, config_.limits);
  const auto original = cursor;
  if (recover && !stop_at_cut) {cursor.invalidate();}
  if (!cut && !arcs.empty() && cursor.done()) {
    draining_ = true;
    return;
  }
  // Only the retained parent sets the boundary speed, not the current odometry.
  const auto incoming = arcs.empty() ? Velocity{} :
    arcs[cut ? cut->count - 1 : arcs.size() - 1].velocity;
  if (!stop_at_cut && !cursor.prepareSafe(end, config_.limits, config_.width, std::ref(check),
    incoming, config_.rollout.horizon))
  {
    tracker_.invalidate();
    if (!blocked_since_ || now().seconds() - blocked_since_ > 2.95) {
      RCLCPP_WARN(get_logger(), "Fit blocked at %.4f %.4f, %zu footprint contacts",
        end.x, end.y, check.contacts.size());
    }
    blocked("no collision-free fit in path corridor");
    return;
  }
  // Fitting can consume part of the lead time for a live parent.
  age = std::max(0., now().seconds() - stamp());
  if (!arcs.empty() && queue_.remaining() - age <= config_.latency) {
    draining_ = true;
    return;
  }
  if (cut) {
    const auto current = replacementCut();
    if (!current || current->count != cut->count) {return;}
  }
  if (!arcs.empty() && !replacing_ && (stop_at_cut || !cursor.samePlan(original))) {
    const auto & limits = config_.limits;
    const double xy = original.offset(end), yaw = original.yawOffset(end);
    const double goal_error = original.goalError(end);
    const char * reason = stop_at_cut ? "stop within goal tolerance" :
      recover ? "queue recovery" : original.refitReason(end, limits);
    if (!reason) {reason = "shifted fit blocked";}
    refit_ = {reason, xy, yaw, goal_error};
    RCLCPP_INFO(get_logger(), "Refit: %s, xy %.4f, yaw %.4f, predicted goal error %.4f",
      reason, xy, yaw, goal_error);
  }
  auto horizon = cut ? 0. : queue_.remaining() - age;
  while (horizon < queue_time && (!steps_ || *steps_) &&
    (cut || arcs.size() < SegmentQueue::capacity))
  {
    const auto v = stop_at_cut ? Velocity{} : cursor.take();
    if (v.v == 0 && v.w == 0) {
      if (!arcs.empty()) {
        draining_ = true;
        if (cut) {
          if (!queue_.feasible(*cut, speed(), config_.width, age + config_.latency)) {
            brake("infeasible replacement stop");
            return;
          }
          arcs.resize(cut->count);
          Command stop;
          stop.after_id = arcs.back().id;
          send(stop, "replacement stop");
        }
        return;
      }
      tracker_ = cursor;
      if (queue_.arrived(tracker_, pose, endpoint_, config_.limits)) {
        finish(Result::NONE, "reached goal");
      } else {
        tracker_.invalidate();
        blocked("fit exhausted outside goal tolerance");
      }
      return;
    }
    Command cmd;
    cmd.id = next_++;
    cmd.linear = v.v;
    cmd.rot = v.w;
    cmd.duration.nanosec = static_cast<uint32_t>(arc_time * 1e9);
    Arc arc{cmd.id, {cmd.linear, cmd.rot}, cursor};
    SegmentQueue candidate{{arc}};
    if (!candidate.sweep(end, check, 1)) {
      blocked("collision in new arc");
      return;
    }
    if (cut) {
      if (!queue_.feasible(*cut, speed(), config_.width, age + config_.latency,
        queue_.brakingCredit(*cut, config_.width, arc.velocity)))
      {
        draining_ = true;
        return;
      }
      arcs.resize(cut->count);
      if (replacing_) {
        for (auto & a : arcs) {a.cursor = tracker_;}
      }
      draining_ = false;
      horizon = queue_.remaining() - age;
      replacing_ = false;
      cut.reset();
    }
    if (!arcs.empty()) {
      cmd.after_id = arcs.back().id;
    } else {
      wait_until_ = now().seconds() + config_.latency + config_.timeout;
    }
    send(cmd, "arc");
    arcs.push_back(arc);
    if (steps_) {--*steps_;}
    horizon += arc_time;
    blocked_since_ = 0;
  }
}
}  // namespace arips_controller

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto server = std::make_shared<arips_controller::Server>();
  rclcpp::spin(server->get_node_base_interface());
  rclcpp::shutdown();
}
