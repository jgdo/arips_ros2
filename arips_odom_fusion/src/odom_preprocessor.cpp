#include <algorithm>
#include <cmath>
#include <deque>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>

#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>

using Odom = nav_msgs::msg::Odometry;
using Flag = std_msgs::msg::Bool;

struct Pose
{
  double t, x, y, yaw;
};

double wrap(double a) {return std::atan2(std::sin(a), std::cos(a));}

std::optional<Pose> pose(const Odom & m)
{
  const auto & p = m.pose.pose;
  const auto & q = p.orientation;
  if (m.header.frame_id != "odom" || m.child_frame_id != "arips_wheel_center" ||
    !std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(p.position.z) ||
    !std::isfinite(p.position.x) || !std::isfinite(p.position.y) ||
    !(std::abs(std::hypot(q.z, q.w) - 1.0) < 0.01)) {return std::nullopt;}
  return Pose{rclcpp::Time(m.header.stamp).seconds(), p.position.x, p.position.y,
    2 * std::atan2(q.z, q.w)};
}

// Compare the same interval in each sensor's own starting base frame.
double forward(const Pose & a, const Pose & b)
{
  return ((b.x - a.x) * std::cos(a.yaw) + (b.y - a.y) * std::sin(a.yaw)) / (b.t - a.t);
}

class Preprocessor : public rclcpp::Node {
public:
  Preprocessor()
  : Node("odom_preprocessor")
  {
    wheel_out_ = create_publisher<Odom>("wheel_odom/adjusted", 30);
    laser_out_ = create_publisher<Odom>("csm_odom/adjusted", 30);
    slip_out_ = create_publisher<Flag>("wheel_slip", 30);
    auto qos = rclcpp::SensorDataQoS().keep_last(50);
    wheel_in_ = create_subscription<Odom>("wheel_odom", qos, [this](Odom::SharedPtr m){wheel(*m);});
    laser_in_ = create_subscription<Odom>("csm_odom", qos, [this](Odom::SharedPtr m){laser(*m);});
  }

private:
  double positive(const char *key, double value)
  {
    double v = declare_parameter(key, value);
    if (!std::isfinite(v) || v <= 0) {throw std::invalid_argument(key);}
    return v;
  }
  const bool enabled_ = declare_parameter("enable_slip_detection", true);
  const rclcpp::Duration laser_offset_ = rclcpp::Duration::from_seconds(
    declare_parameter("csm_time_offset", 0.0));
  const double window_ = positive("window", 0.25);
  const double linear_ = positive("linear_threshold", 0.075);
  const double angular_ = positive("angular_threshold", 0.25);
  const double confirm_ = positive("confirm_time", 0.08);
  const double hold_ = positive("hold_time", 0.45);
  const double timeout_ = positive("laser_timeout", 0.35);
  const double multiplier_ = positive("slip_multiplier", 1000.0);
  const double xy_var_ = positive("position_variance", 0.25);
  const double yaw_var_ = positive("yaw_variance", 0.1);
  rclcpp::Publisher<Odom>::SharedPtr wheel_out_, laser_out_;
  rclcpp::Publisher<Flag>::SharedPtr slip_out_;
  rclcpp::Subscription<Odom>::SharedPtr wheel_in_, laser_in_;
  std::deque<Pose> wheels_, scans_;
  std::optional<Pose> last_scan_;
  std::optional<double> suspect_, last_bad_;

  bool pending_ = false;

  void compare_ready()
  {
    if (pending_ && wheels_.back().t >= scans_.back().t) {
      detect(scans_.front(), scans_.back());
      pending_ = false;
    }
  }

  void clear_detection()
  {
    pending_ = false;
    suspect_.reset();
    last_bad_.reset();
    scans_.clear();
  }

  bool slipping(double t) const
  {
    return last_bad_ && t - *last_bad_ < hold_ && !scans_.empty() &&
           t - scans_.back().t < timeout_;
  }

  void wheel(Odom & m)
  {
    auto p = pose(m);
    auto & v = m.twist.twist;
    if (!p || !std::isfinite(v.linear.x) || !std::isfinite(v.angular.z)) {return;}
    if (!wheels_.empty() && p->t <= wheels_.back().t) {return;}
    wheels_.push_back(*p);
    while (p->t - wheels_.front().t > window_ + timeout_ + 0.5) {wheels_.pop_front();}
    if (!scans_.empty() && p->t - scans_.back().t > timeout_) {clear_detection();}
    compare_ready();
    Flag flag;
    flag.data = slipping(p->t);
    slip_out_->publish(flag);
    v.linear.y = 0;  // Differential drive nonholonomic constraint
    m.twist.covariance.fill(0);
    m.twist.covariance[0] = m.twist.covariance[7] = 0.0004;
    m.twist.covariance[35] = 0.0016;
    if (flag.data) {
      for (int i : {0, 7, 35}) {
        m.twist.covariance[i] *= multiplier_;
      }
    }
    wheel_out_->publish(m);
  }

  std::optional<Pose> interpolate(double t) const
  {
    auto b = std::lower_bound(wheels_.begin(), wheels_.end(), t,
        [](const Pose & p, double t){return p.t < t;});
    if (b == wheels_.end()) {return std::nullopt;}
    if (b->t == t) {return *b;}
    if (b == wheels_.begin()) {return std::nullopt;}
    const auto & a = *std::prev(b);
    if (b->t - a.t > 0.12) {return std::nullopt;}
    double f = (t - a.t) / (b->t - a.t);
    return Pose{t, a.x + f * (b->x - a.x), a.y + f * (b->y - a.y),
      a.yaw + f * wrap(b->yaw - a.yaw)};
  }

  void detect(const Pose & a, const Pose & b)
  {
    auto u = interpolate(a.t), v = interpolate(b.t);
    if (!u || !v) {
      suspect_.reset();
      return;
    }
    double dv = forward(*u, *v) - forward(a, b);
    double dw = wrap((v->yaw - u->yaw) - (b.yaw - a.yaw)) / (b.t - a.t);
    if (std::abs(dv) > linear_ || std::abs(dw) > angular_) {
      if (!suspect_) {suspect_ = b.t;}
      if (b.t - *suspect_ >= confirm_ || slipping(b.t)) {last_bad_ = b.t;}
    } else {
      suspect_.reset();
    }
  }

  void laser(Odom & m)
  {
    // CSM inherits the lidar stamp. Align only the fusion copy with wheel time.
    if (m.header.stamp.sec < 0) {return;}
    const rclcpp::Time stamp(m.header.stamp);
    if (stamp.nanoseconds() + laser_offset_.nanoseconds() < 0) {return;}
    m.header.stamp = stamp + laser_offset_;
    auto p = pose(m);
    if (!p || wheels_.empty() || std::abs(wheels_.back().t - p->t) > timeout_) {return;}
    // Keep the last accepted sample across detector timeouts: an outlier
    // immediately after an outage must still pass the motion bounds.
    if (last_scan_) {
      const auto & prev = *last_scan_;
      double dt = p->t - prev.t;
      if (dt <= 0) {return;}
      if (dt > timeout_) {clear_detection();}
      if (std::hypot(p->x - prev.x, p->y - prev.y) > 0.8 * dt + 0.01 ||
        std::abs(wrap(p->yaw - prev.yaw)) > 2.0 * dt + 0.02) {return;}
    }
    last_scan_ = *p;
    scans_.push_back(*p);
    while (scans_.size() > 1 && p->t - scans_[1].t >= window_) {scans_.pop_front();}
    // If a scan arrives before its bracketing wheel sample, compare as
    // soon as the next wheel message arrives instead of extrapolating.
    pending_ = enabled_ && p->t - scans_.front().t >= window_;
    compare_ready();
    m.pose.covariance.fill(0);
    m.pose.covariance[0] = m.pose.covariance[7] = slipping(p->t) ? 0.0004 : xy_var_;
    m.pose.covariance[35] = slipping(p->t) ? 0.0009 : yaw_var_;
    laser_out_->publish(m);
  }
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<Preprocessor>());
  rclcpp::shutdown();
}
