#include "collision.hpp"
#include "control_costmap.hpp"
#include "free_goal.hpp"
#include "path_tracker.hpp"

#include <arips_controller_msgs/msg/tracking_diagnostics.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav2_costmap_2d/clear_costmap_service.hpp>
#include <nav2_msgs/action/follow_path.hpp>
#include <nav2_ros_common/node_thread.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <tf2/utils.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

namespace arips_controller
{
using Action = nav2_msgs::action::FollowPath;
using Goal = rclcpp_action::ServerGoalHandle<Action>;
using Result = Action::Result;
using Odom = nav_msgs::msg::Odometry;
using Path = nav_msgs::msg::Path;
using Twist = geometry_msgs::msg::TwistStamped;
using Flag = std_msgs::msg::Bool;
using Pause = std_srvs::srv::SetBool;
using Return = nav2::CallbackReturn;
using Diagnostics = arips_controller_msgs::msg::TrackingDiagnostics;

// FollowPath server that steers continuously with /cmd_vel.
class TrackingServer : public nav2::LifecycleNode
{
  TrackingParams params_;
  double frequency_ = 25, timeout_ = .5, stale_grace_ = .2, horizon_ = 1.5;
  double obstacle_margin_ = .1, tight_speed_ = .08, patience_ = 3, route_patience_ = 1;
  double max_sidestep_ = .04;
  static constexpr double route_check_period = .2, sidestep_range = .6;
  bool use_fused_pose_ = false;

  std::shared_ptr<SegmentCostmap> map_;
  std::unique_ptr<nav2::NodeThread> thread_;
  std::unique_ptr<nav2_costmap_2d::ClearCostmapService> clear_;
  SegmentCostmap::RefreshStats refresh_;
  nav2::Publisher<Twist>::SharedPtr commands_;
  nav2::Publisher<Diagnostics>::SharedPtr diagnostics_;
  nav2::Publisher<Path>::SharedPtr reference_, predicted_;
  nav2::Publisher<Flag>::SharedPtr state_;
  nav2::Subscription<Odom>::SharedPtr odom_sub_;
  nav2::Subscription<Flag>::SharedPtr slip_sub_;
  rclcpp::Subscription<Twist>::SharedPtr twist_sub_;
  rclcpp::Service<Pause>::SharedPtr pause_;
  rclcpp_action::Server<Action>::SharedPtr action_;
  rclcpp::TimerBase::SharedPtr timer_;

  std::shared_ptr<Goal> goal_;
  std::optional<PathTracker> tracker_;
  std::string frame_, limiter_, stop_reason_;
  Odom::ConstSharedPtr odom_;
  Pose map_to_odom_{};
  bool have_map_ = false;
  CommandHistory history_;
  WheelScale scale_;
  double slip_until_ = 0, last_motion_ = 0, last_cycle_ = 0, last_fresh_ = 0, held_since_ = 0;
  // The route ahead: last check, first time it was blocked, travel to contact.
  double accepted_ = 0;  // Start of the current goal.
  double route_checked_ = 0, blocked_since_ = 0, route_contact_ = INFINITY;
  bool active_ = false, paused_ = false;
  std::optional<Steady::time_point> previous_;

public:
  TrackingServer() : LifecycleNode("tracking_controller") {}

  Return on_configure(const rclcpp_lifecycle::State &) override
  {
    if (!readParameters()) {return Return::FAILURE;}
    use_fused_pose_ = declare_or_get_parameter("use_fused_pose", false);
    scale_ = WheelScale(declare_or_get_parameter("FollowPath.initial_wheel_scale", 1.));
    if (!map_) {
      map_ = std::make_shared<SegmentCostmap>(
        "local_costmap", get_namespace(), get_parameter("use_sim_time").as_bool());
    }
    map_->configure();
    clear_ = std::make_unique<nav2_costmap_2d::ClearCostmapService>(
      std::static_pointer_cast<nav2::LifecycleNode>(shared_from_this()), *map_);
    thread_ = std::make_unique<nav2::NodeThread>(map_);
    commands_ = create_publisher<Twist>("cmd_vel", rclcpp::QoS(1));
    diagnostics_ = create_publisher<Diagnostics>(
      "arips_controller/tracking_diagnostics", rclcpp::QoS(5));
    reference_ = create_publisher<Path>(
      "arips_controller/reference_path", rclcpp::QoS(1).transient_local());
    predicted_ = create_publisher<Path>("arips_controller/predicted_path", rclcpp::QoS(1));
    state_ = create_publisher<Flag>("arips_controller/paused", rclcpp::QoS(1).transient_local());
    odom_sub_ = create_subscription<Odom>("odom", [this](Odom::ConstSharedPtr msg) {
      odom_ = msg;
      updateScale();
    }, rclcpp::QoS(10));
    slip_sub_ = create_subscription<Flag>("wheel_slip", [this](Flag::ConstSharedPtr msg) {
      if (msg->data) {slip_until_ = now().seconds() + .5;}
    }, rclcpp::QoS(10));
    // Any other source of velocity takes over. Do not react to our own.
    // The velocity smoother still repeats the stop of a finished door action
    // when the next goal starts.
    rclcpp::SubscriptionOptions options;
    options.ignore_local_publications = true;
    twist_sub_ = rclcpp::create_subscription<Twist>(*this, "cmd_vel",
      rclcpp::SensorDataQoS(), [this](Twist::ConstSharedPtr msg) {
        const auto & twist = msg->twist;
        if (goal_ && !paused_ &&
          isTakeover({twist.linear.x, twist.angular.z}, now().seconds() - accepted_))
        {finish(Result::FAILED_TO_MAKE_PROGRESS, "cmd_vel takeover", false);}
      }, options);
    pause_ = rclcpp_lifecycle::LifecycleNode::create_service<Pause>("arips_controller/set_paused",
      [this](Pause::Request::SharedPtr req, Pause::Response::SharedPtr res) {
        res->success = active_;
        if (active_) {setPaused(req->data);}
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
    commands_->on_activate();
    diagnostics_->on_activate();
    reference_->on_activate();
    predicted_->on_activate();
    state_->on_activate();
    active_ = true;
    setPaused(false);
    timer_ = create_timer(std::chrono::duration<double>(1 / frequency_), [this] {tick();});
    createBond();
    return Return::SUCCESS;
  }

  Return on_deactivate(const rclcpp_lifecycle::State &) override
  {
    active_ = false;
    timer_.reset();
    if (goal_) {finish(Result::UNKNOWN, "deactivated");}
    commands_->on_deactivate();
    diagnostics_->on_deactivate();
    reference_->on_deactivate();
    predicted_->on_deactivate();
    state_->on_deactivate();
    map_->deactivate();
    destroyBond();
    return Return::SUCCESS;
  }

  Return on_cleanup(const rclcpp_lifecycle::State &) override
  {
    action_.reset();
    pause_.reset();
    twist_sub_.reset();
    slip_sub_.reset();
    odom_sub_.reset();
    commands_.reset();
    diagnostics_.reset();
    reference_.reset();
    predicted_.reset();
    state_.reset();
    clear_.reset();
    map_->cleanup();
    thread_.reset();
    return Return::SUCCESS;
  }

private:
  // Motion parameters are read again for every goal, so they can be tuned
  // with "ros2 param set" between two runs.
  bool readParameters()
  {
    auto p = params_;
    std::string error;
    auto read = [&](const char * name, double & value, bool zero = false) {
        value = declare_or_get_parameter(std::string("FollowPath.") + name, value);
        if (!std::isfinite(value) || value < 0 || (!zero && value == 0)) {error = name;}
      };
    read("max_vel", p.max_vel);
    read("max_rot_vel", p.max_rot_vel);
    read("max_centrifugal_accel", p.max_centrifugal_accel);
    read("deceleration", p.deceleration);
    read("rot_acceleration", p.rot_acceleration);
    read("near_obstacle_speed", p.near_obstacle_speed);
    read("near_obstacle_distance", p.near_obstacle_distance);
    read("clear_obstacle_distance", p.clear_obstacle_distance);
    read("wheel_acceleration", p.wheel_acceleration);
    read("brake_acceleration", p.brake_acceleration);
    read("wheel_distance", p.wheel_distance);
    read("goal_slowdown_distance", p.goal_slowdown_distance);
    read("goal_crawl_distance", p.goal_crawl_distance, true);
    read("goal_approach_speed", p.goal_approach_speed);
    read("goal_approach_rot_vel", p.goal_approach_rot_vel);
    read("smoothing_tolerance", p.smoothing_tolerance);
    read("convergence_distance", p.convergence_distance);
    read("feedback_fade_distance", p.feedback_fade_distance);
    read("max_lateral_error", p.max_lateral_error);
    read("max_feedback_curvature", p.max_feedback_curvature);
    read("align_angle", p.align_angle);
    read("correction_time", p.correction_time);
    read("max_correction", p.max_correction, true);
    read("min_travel", p.min_travel, true);
    read("goal_xy_tolerance", p.goal_xy_tolerance);
    read("goal_yaw_tolerance", p.goal_yaw_tolerance);
    read("pivot_tolerance", p.pivot_tolerance);
    read("max_deviation", p.max_deviation);
    read("control_latency", p.latency, true);
    read("data_timeout", timeout_);
    read("stale_grace_time", stale_grace_, true);
    read("collision_lookahead_time", horizon_);
    read("obstacle_margin", obstacle_margin_, true);
    read("tight_speed", tight_speed_);
    read("max_sidestep", max_sidestep_, true);
    read("blocked_timeout", patience_);
    read("route_blocked_timeout", route_patience_);
    // The timer period is fixed at activation.
    if (!active_) {
      frequency_ = declare_or_get_parameter("controller_frequency", frequency_);
      if (!(frequency_ >= 5 && frequency_ <= 200)) {error = "controller_frequency";}
    }
    p.period = 1 / frequency_;
    if (p.goal_slowdown_distance <= p.goal_crawl_distance) {
      error = "goal_slowdown_distance must exceed goal_crawl_distance";
    }
    if (p.clear_obstacle_distance <= p.near_obstacle_distance) {
      error = "clear_obstacle_distance must exceed near_obstacle_distance";
    }
    if (!error.empty()) {
      RCLCPP_ERROR(get_logger(), "Invalid FollowPath parameter: %s", error.c_str());
      return false;
    }
    params_ = p;
    return true;
  }

  void setPaused(bool value)
  {
    paused_ = value;
    held_since_ = 0;
    Flag msg;
    msg.data = value;
    state_->publish(msg);
  }

  void send(Velocity cmd)
  {
    Twist msg;
    msg.header.stamp = now();
    msg.header.frame_id = "arips_wheel_center";
    msg.twist.linear.x = cmd.v / scale_.value();
    msg.twist.angular.z = cmd.w;
    commands_->publish(msg);
    const double t = now().seconds();
    history_.add(t, cmd);
    if (cmd.v || cmd.w) {last_motion_ = t;}
  }

  void finish(uint16_t code, const std::string & reason, bool stop = true)
  {
    // The drive ramps down from a zero command on its own. After a takeover
    // the other publisher owns the base.
    if (stop && !paused_) {send({});} else {history_.clear();}
    auto result = std::make_shared<Result>();
    result->error_code = code;
    result->error_msg = code ? reason : "";
    if (goal_->is_canceling()) {
      goal_->canceled(result);
    } else if (code) {
      goal_->abort(result);
    } else {
      goal_->succeed(result);
    }
    stop_reason_ = reason;
    RCLCPP_INFO(get_logger(), "FollowPath ended: %s", reason.c_str());
    goal_.reset();
    tracker_.reset();
    held_since_ = 0;
  }

  static std::vector<Pose> pathPoints(const Path & path)
  {
    std::vector<Pose> points;
    for (const auto & p : path.poses) {
      const auto & pos = p.pose.position;
      const double yaw = tf2::getYaw(p.pose.orientation);
      if ((!p.header.frame_id.empty() && p.header.frame_id != path.header.frame_id) ||
        !std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(yaw)) {return {};}
      points.push_back({pos.x, pos.y, yaw});
    }
    return points;
  }

  void publishPath(nav2::Publisher<Path> & publisher, const std::vector<Pose> & points)
  {
    Path msg;
    msg.header.stamp = now();
    msg.header.frame_id = frame_;
    for (const auto & p : points) {
      auto & out = msg.poses.emplace_back();
      out.header = msg.header;
      out.pose.position.x = p.x;
      out.pose.position.y = p.y;
      out.pose.orientation.z = std::sin(p.yaw / 2);
      out.pose.orientation.w = std::cos(p.yaw / 2);
    }
    publisher.publish(msg);
  }

  void accept(std::shared_ptr<Goal> goal)
  {
    const auto & request = *goal->get_goal();
    if (!request.controller_id.empty() && request.controller_id != "FollowPath") {
      auto error = std::make_shared<Result>();
      error->error_code = Result::INVALID_CONTROLLER;
      error->error_msg = "unknown controller: " + request.controller_id;
      goal->abort(error);
      return;
    }
    Velocity last{};
    if (goal_) {
      if (tracker_) {last = tracker_->last();}
      auto old = std::make_shared<Result>();
      old->error_msg = "preempted";
      if (goal_->is_canceling()) {goal_->canceled(old);} else {goal_->abort(old);}
    }
    goal_ = goal;
    accepted_ = now().seconds();
    tracker_.reset();
    stop_reason_.clear();
    held_since_ = route_checked_ = blocked_since_ = 0;
    route_contact_ = INFINITY;
    if (!readParameters()) {
      finish(Result::UNKNOWN, "invalid parameters");
      return;
    }
    const auto points = pathPoints(request.path);
    if (points.empty() || request.path.header.frame_id.empty()) {
      finish(Result::INVALID_PATH, "invalid path");
      return;
    }
    frame_ = request.path.header.frame_id;
    // The new path starts at the measured pose. Localization shifts since the
    // last goal must not be fed into its steering.
    have_map_ = false;
    ReferencePath path;
    try {
      const auto footprint = map_->getRobotFootprint();
      const auto local = transform(map_->getGlobalFrameID(), frame_);
      auto & map = *map_->getCostmap();
      std::lock_guard lock(*map.getMutex());
      FootprintCheck check(map, footprint, local);
      // Beyond the local costmap nothing is known yet.
      path = ReferencePath::build(points, params_, [&](Pose p) {
        const auto cells = check.overlap(p);
        return cells && cells != SIZE_MAX;
      });
    } catch (const tf2::TransformException & ex) {
      finish(Result::TF_ERROR, ex.what());
      return;
    }
    if (!path.error.empty()) {
      finish(Result::INVALID_PATH, path.error);
      return;
    }
    std::vector<Pose> drawn{points.front()};
    for (const auto & leg : path.legs) {
      for (const auto & piece : leg.pieces) {drawn.push_back(piece.start);}
      drawn.push_back(leg.end);
    }
    publishPath(*reference_, drawn);
    tracker_.emplace(std::make_shared<const ReferencePath>(std::move(path)), params_, last);
    last_cycle_ = last_fresh_ = now().seconds();
    RCLCPP_INFO(get_logger(), "Tracking %zu legs, %.2f m, wheel scale %.3f",
      tracker_->path().legs.size(), tracker_->remaining(), scale_.value());
  }

  Pose transform(const std::string & target, const std::string & source)
  {
    const auto t = map_->getTfBuffer()->lookupTransform(target, source, tf2::TimePointZero);
    return {t.transform.translation.x, t.transform.translation.y, tf2::getYaw(t.transform.rotation)};
  }

  static Pose compose(Pose a, Pose b)
  {
    const double c = std::cos(a.yaw), s = std::sin(a.yaw);
    return {a.x + c * b.x - s * b.y, a.y + s * b.x + c * b.y, a.yaw + b.yaw};
  }

  Pose wheelPose() const
  {
    const auto & p = odom_->pose.pose;
    return {p.position.x, p.position.y, tf2::getYaw(p.orientation)};
  }

  // The wheel pose and the EKF have independent origins on the robot.
  Pose odomPose()
  {
    if (!use_fused_pose_) {return wheelPose();}
    const auto t = map_->getTfBuffer()->lookupTransform(
      odom_->header.frame_id, odom_->child_frame_id, rclcpp::Time(odom_->header.stamp),
      rclcpp::Duration::from_seconds(.04)).transform;
    return {t.translation.x, t.translation.y, tf2::getYaw(t.rotation)};
  }

  void updateScale()
  {
    if (!use_fused_pose_ || !map_) {return;}
    if (now().seconds() < slip_until_) {
      scale_.reset();
      return;
    }
    // A missing transform only skips this sample.
    const auto stamp = rclcpp::Time(odom_->header.stamp);
    if (map_->getTfBuffer()->canTransform(odom_->header.frame_id, odom_->child_frame_id,
      tf2_ros::fromRclcpp(stamp)))
    {
      try {
        scale_.update(wheelPose(), odomPose());
      } catch (const tf2::TransformException &) {
      }
    }
  }

  // Follow the closed loop ahead and allow only a speed that can stop
  // before the first contact of the robot body. Where only the padding touches
  // an obstacle, continue slowly. After a localization jump the body may
  // already overlap a mapped wall. Then allow what does not make it worse.
  double obstacleCap(
    Pose pose, FootprintCheck & body, FootprintCheck & padded, size_t overlap,
    std::vector<Pose> & trace)
  {
    trace.assign(1, pose);
    if (overlap == SIZE_MAX) {return 0;}
    double cap = padded.overlap(pose) ? tight_speed_ : INFINITY;
    auto ahead = *tracker_;
    double travel = 0;
    const double dt = params_.period;
    for (double t = 0; t < horizon_; t += dt) {
      const auto last = ahead.last();
      const auto out = ahead.step(pose, dt, INFINITY, !last.v && !last.w);
      if (out.phase == PathTracker::Phase::Done || out.phase == PathTracker::Phase::Failed) {break;}
      const double length = ref::wheelPeak(out.cmd.v, out.cmd.w, params_.wheel_distance) * dt;
      const int n = std::max(1, int(std::ceil(length / .01)));
      for (int i = 0; i < n; ++i) {
        pose = predict(pose, out.cmd, dt / n);
        if (body.overlap(pose) > overlap) {
          const double room = travel + length * i / n - obstacle_margin_;
          return room > 0 ? std::min(cap, std::sqrt(2 * params_.deceleration * room)) : 0;
        }
        if (std::isinf(cap) && padded.overlap(pose)) {cap = tight_speed_;}
      }
      travel += length;
      trace.push_back(pose);
    }
    return cap;
  }

  // Localization errors of a few centimetres move the reference into the wall
  // of a narrow passage. Find the smallest shift that keeps the next stretch
  // free: with the padding if possible, otherwise at least for the body.
  Pose findSidestep(FootprintCheck & body, FootprintCheck & padded) const
  {
    const auto isFree = [&](Pose shift, FootprintCheck & check) {
        bool free = true;
        tracker_->ahead([&](Pose p, double travel) {
          if (travel > sidestep_range) {return false;}
          const auto cells = check.overlap({p.x + shift.x, p.y + shift.y, p.yaw});
          free = !cells || cells == SIZE_MAX;
          return !cells;
        });
        return free;
      };
    if (isFree({}, padded)) {return {};}
    const auto shifts = freeGoals({}, max_sidestep_, [](Pose) {return false;});
    for (auto * check : {&padded, &body}) {
      if (check == &body && isFree({}, body)) {return {};}
      for (const auto & shift : shifts) {
        if (isFree(shift, *check)) {return shift;}
      }
    }
    return tracker_->sidestep();
  }

  // Travel to the first contact on the rest of the route, as far as the local
  // costmap reaches. This finds an obstacle long before obstacleCap does.
  double routeContact(FootprintCheck & body, size_t overlap) const
  {
    double contact = INFINITY;
    tracker_->ahead([&](Pose pose, double travel) {
      const auto shift = tracker_->sidestep();
      const auto cells = body.overlap({pose.x + shift.x, pose.y + shift.y, pose.yaw});
      if (cells <= overlap) {return true;}
      if (cells != SIZE_MAX) {contact = travel;}
      return false;
    });
    return contact;
  }

  // Ramp down and keep the goal for a while. Motion resumes by itself.
  const char * hold(
    const std::string & reason, double dt, const char * state,
    uint16_t error = Result::PATIENCE_EXCEEDED)
  {
    const double t = now().seconds();
    if (!held_since_) {
      held_since_ = t;
      RCLCPP_WARN(get_logger(), "Holding: %s", reason.c_str());
    }
    stop_reason_ = limiter_ = reason;
    send(tracker_->stop(dt).cmd);
    if (t - held_since_ > patience_) {finish(error, reason);}
    return state;
  }

  void tick()
  {
    const auto start = Steady::now();
    Diagnostics msg;
    msg.header.stamp = now();
    map_->sampleLayers(msg);
    limiter_.clear();
    msg.state = cycle(msg);
    msg.limiter = limiter_;
    msg.stop_reason = stop_reason_;
    msg.wheel_scale = scale_.value();
    msg.wheel_scale_samples = scale_.samples();
    msg.wheel_slip = now().seconds() < slip_until_;
    const auto ms = [](auto d) {return std::chrono::duration<double, std::milli>(d).count();};
    msg.cycle_interval_ms = previous_ ? ms(start - *previous_) : 0;
    msg.controller_duration_ms = ms(Steady::now() - start);
    previous_ = start;
    diagnostics_->publish(msg);
  }

  const char * cycle(Diagnostics & msg)
  {
    if (!goal_) {return paused_ ? "Paused" : "Idle";}
    if (goal_->is_canceling()) {
      finish(Result::NONE, "cancel");
      return "Canceled";
    }
    const double t = now().seconds();
    const double dt = std::clamp(t - last_cycle_, .5 * params_.period, 2 * params_.period);
    last_cycle_ = t;
    if (paused_) {
      // Stay silent once stopped, so the robot can be teleoperated.
      if (tracker_->last().v || tracker_->last().w) {send(tracker_->stop(dt).cmd);}
      last_fresh_ = t;
      return "Paused";
    }
    const double age = odom_ ? t - rclcpp::Time(odom_->header.stamp).seconds() : INFINITY;
    msg.pose_age = age;
    if (age > timeout_) {return hold("stale odometry", dt, "Stale odometry");}

    if (map_->currentForControl(refresh_)) {last_fresh_ = t;}
    msg.costmap_stale_time = t - last_fresh_;
    if (t - last_fresh_ > stale_grace_) {return hold("stale costmap", dt, "Stale costmap");}

    Pose measured, local, center;
    try {
      const auto odom = odomPose();
      const auto correction = transform(frame_, odom_->header.frame_id);
      measured = compose(correction, odom);
      if (have_map_) {tracker_->correct(compose(map_to_odom_, odom), measured);}
      map_to_odom_ = correction;
      have_map_ = true;
      local = transform(map_->getGlobalFrameID(), frame_);
      center = transform(map_->getBaseFrameID(), "base_link");
    } catch (const tf2::TransformException & ex) {
      return hold(ex.what(), dt, "Transform unavailable");
    }

    const auto & twist = odom_->twist.twist;
    // Commands sent after the pose sample are not visible in it yet.
    const bool rest = !tracker_->last().v && !tracker_->last().w &&
      ref::wheelPeak(twist.linear.x, twist.angular.z, params_.wheel_distance) < 1e-3 &&
      t - last_motion_ > params_.latency + age;
    const Pose pose = rest ? measured : history_.predict(measured, t - age - params_.latency, t);
    msg.goal_distance = fit::distance(measured, tracker_->path().goal);
    if (tracker_->deviation(pose) > params_.max_deviation) {
      finish(Result::FAILED_TO_MAKE_PROGRESS, "trajectory deviation exceeded");
      return "Trajectory deviation exceeded";
    }

    double cap;
    Velocity limit;
    std::vector<Pose> trace;
    {
      const auto footprint = map_->getUnpaddedRobotFootprint();
      const auto padded_footprint = map_->getRobotFootprint();
      auto & map = *map_->getCostmap();
      std::lock_guard lock(*map.getMutex());
      FootprintCheck body(map, footprint, local), padded(map, padded_footprint, local);
      const auto overlap = body.overlap(pose);
      limit = obstacleLimit(
        body.nearestObstacle(compose(pose, center), params_.clear_obstacle_distance), params_);
      tracker_->setLimit(limit);
      const bool check_route = t - route_checked_ >= route_check_period;
      if (check_route) {tracker_->setSidestep(findSidestep(body, padded));}
      cap = obstacleCap(pose, body, padded, overlap, trace);
      if (check_route) {
        route_checked_ = t;
        route_contact_ = routeContact(body, overlap);
        if (std::isinf(route_contact_)) {
          blocked_since_ = 0;
        } else if (!blocked_since_) {
          blocked_since_ = t;
          RCLCPP_WARN(get_logger(), "Route blocked in %.2f m", route_contact_);
        }
      }
    }
    msg.route_contact_distance = std::isfinite(route_contact_) ? route_contact_ : -1;
    publishPath(*predicted_, trace);
    msg.obstacle_speed_cap = std::isfinite(cap) ? cap : -1;
    // Nothing is left to drive once the robot rests at the goal. A cell that
    // touches the footprint there must not turn arrival into a failure.
    const bool settled = rest && tracker_->leg() >= tracker_->path().legs.size() &&
      msg.goal_distance <= params_.goal_xy_tolerance &&
      std::abs(angle(tracker_->path().goal.yaw - pose.yaw)) <= params_.goal_yaw_tolerance;
    if (settled) {cap = INFINITY;}
    // The behavior tree plans again on this error code only.
    if (cap < .02) {return hold("obstacle ahead", dt, "Blocked", Result::NO_VALID_CONTROL);}

    // Do not drive up to an obstacle that stays. Stop here and plan again,
    // while there is still room to go around.
    if (blocked_since_ && t - blocked_since_ > route_patience_) {
      stop_reason_ = limiter_ = "obstacle on the route";
      send(tracker_->stop(dt).cmd);
      if (rest) {finish(Result::NO_VALID_CONTROL, "obstacle on the route");}
      return "Blocked";
    }

    const auto out = tracker_->step(pose, dt, cap, rest);
    if (out.phase == PathTracker::Phase::Done) {
      RCLCPP_INFO(get_logger(), "Goal error %.1f mm, %.2f deg, wheel scale %.3f",
        1000 * msg.goal_distance, out.heading * 180 / fit::pi, scale_.value());
      finish(Result::NONE, "reached goal");
      return "Reached goal";
    }
    if (out.phase == PathTracker::Phase::Failed) {
      finish(Result::FAILED_TO_MAKE_PROGRESS, "stopped " +
        std::to_string(int(std::round(1000 * msg.goal_distance))) + " mm from the goal");
      return "Goal missed";
    }
    if (held_since_) {
      held_since_ = 0;
      RCLCPP_INFO(get_logger(), "Resuming");
    }
    send(out.cmd);
    const size_t i = tracker_->leg();
    const auto & legs = tracker_->path().legs;
    if (i < legs.size() && legs[i].direction) {
      msg.planned_speed = legs[i].speed(tracker_->progress());
    }
    const bool near = limit.v < msg.planned_speed;
    msg.planned_speed = std::min(msg.planned_speed, limit.v);
    limiter_ = std::isfinite(cap) && cap < msg.planned_speed ? "obstacle" :
      near ? "near obstacle" :
      std::abs(out.cmd.v) < .9 * msg.planned_speed ? "steering or ramp" : "path";
    msg.leg = i;
    msg.remaining = out.remaining;
    msg.lateral_error = out.lateral;
    msg.heading_error = out.heading;
    msg.correction_x = tracker_->offset().x;
    msg.correction_y = tracker_->offset().y;
    msg.correction_yaw = tracker_->offset().yaw;
    msg.linear_velocity = out.cmd.v;
    msg.angular_velocity = out.cmd.w;

    auto feedback = std::make_shared<Action::Feedback>();
    auto & f = feedback->tracking_feedback;
    f.header.frame_id = frame_;
    f.header.stamp = odom_->header.stamp;
    f.robot_pose.header = f.header;
    f.robot_pose.pose.position.x = measured.x;
    f.robot_pose.pose.position.y = measured.y;
    f.robot_pose.pose.orientation.z = std::sin(measured.yaw / 2);
    f.robot_pose.pose.orientation.w = std::cos(measured.yaw / 2);
    f.distance_to_goal = msg.goal_distance;
    f.speed = std::abs(twist.linear.x);
    f.remaining_path_length = out.remaining;
    goal_->publish_feedback(feedback);
    return i >= legs.size() ? "Final orientation" :
           out.phase == PathTracker::Phase::Pivot ? "Turning" : "Tracking";
  }
};
}  // namespace arips_controller

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto server = std::make_shared<arips_controller::TrackingServer>();
  rclcpp::spin(server->get_node_base_interface());
  rclcpp::shutdown();
}
