#include <algorithm>
#include <cmath>
#include <complex>
#include <deque>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "std_msgs/msg/bool.hpp"
#include "tf2_ros/buffer.hpp"
#include "tf2_ros/transform_listener.hpp"

using Scan = sensor_msgs::msg::LaserScan;
using Odom = nav_msgs::msg::Odometry;
using Point = std::complex<double>;

struct Pose
{
  Point xy;
  double yaw;
};

struct Sample
{
  double t;
  Pose pose;
  Point velocity;
  double omega;
};

double yaw(const geometry_msgs::msg::Quaternion & q)
{
  return std::atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z));
}

class Deskew : public rclcpp::Node
{
public:
  Deskew()
  : Node("laser_deskew")
  {
    if (!(std::isfinite(offset_) && buffer_time_ > 0 && gap_ > 0 && wait_ >= 0 &&
      extrapolate_ >= 0 &&
      reference_ >= 0 && reference_ <= 1 && phase_ >= 0 && phase_ < 1))
    {
      throw std::invalid_argument("Invalid deskew timing parameters");
    }
    auto qos = rclcpp::SensorDataQoS();
    output_ = create_publisher<Scan>("dscan", qos);
    slip_ = create_subscription<std_msgs::msg::Bool>("wheel_slip", qos,
        [this](const std_msgs::msg::Bool & m) {slipping_ = m.data;});
    wheels_ = create_subscription<Odom>("wheel_odom", qos,
        [this](const Odom & m) {
          if (m.child_frame_id != base_) {return;}
          const auto & p = m.pose.pose;
          const auto & v = m.twist.twist;
          double t = rclcpp::Time(m.header.stamp).seconds();
          if (!history_.empty() && t <= history_.back().t) {
            if (history_.back().t - t < buffer_time_) {return;}
            history_.clear();
          }
          history_.push_back({t, {{p.position.x, p.position.y}, yaw(p.orientation)},
            {v.linear.x, v.linear.y}, v.angular.z});
          while (history_.front().t < t - buffer_time_) {history_.pop_front();}
          flush();
      });
    scans_ = create_subscription<Scan>("scan_raw", qos,
        [this](Scan::ConstSharedPtr s) {
          pending_.push_back({s, now().seconds() + wait_});
          flush();
      });
    timer_ = create_timer(std::chrono::milliseconds(2), [this](){flush();});
  }

private:
  const std::string base_ = declare_parameter("base_frame", "arips_wheel_center");
  const std::string laser_ = declare_parameter("laser_frame", "laser_frame");
  const double buffer_time_ = declare_parameter("odom_buffer_duration", 1.0);
  const double gap_ = declare_parameter("max_odom_gap", 0.12);
  const double wait_ = declare_parameter("max_wait_time", 0.03);
  const double extrapolate_ = declare_parameter("max_extrapolation", 0.10);
  const double reference_ = declare_parameter("reference_time_fraction", 0.5);
  const double offset_ = declare_parameter("scan_time_offset", 0.0);
  const double phase_ = declare_parameter("scan_phase_offset", 0.0);
  const bool reverse_ = declare_parameter("reverse_scan_time", true);
  const bool disable_ = declare_parameter("disable_during_slip", true);
  const bool passthrough_ = declare_parameter("passthrough_on_failure", true);
  tf2_ros::Buffer tf_{get_clock()};
  tf2_ros::TransformListener listener_{tf_};
  rclcpp::Publisher<Scan>::SharedPtr output_;
  rclcpp::Subscription<Scan>::SharedPtr scans_;
  rclcpp::Subscription<Odom>::SharedPtr wheels_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr slip_;
  rclcpp::TimerBase::SharedPtr timer_;
  std::deque<Sample> history_;
  std::deque<std::pair<Scan::ConstSharedPtr, double>> pending_;
  bool slipping_ = false;

  std::optional<Pose> poseAt(double t) const
  {
    auto b = std::lower_bound(history_.begin(), history_.end(), t,
        [](const Sample & s, double time){return s.t < time;});
    if (b != history_.end() && b->t == t) {return b->pose;}
    if (b == history_.begin()) {return std::nullopt;}
    const auto & a = *std::prev(b);
    double dt = t - a.t;
    if (b == history_.end()) {
      if (dt > extrapolate_) {return std::nullopt;}
      // Integrate a constant body-frame twist along a circular arc.
      double half = a.omega * dt / 2;
      double scale = std::abs(half) < 1e-8 ? 1 : std::sin(half) / half;
      return Pose{a.pose.xy + a.velocity * dt * scale * std::polar(1., a.pose.yaw + half),
        a.pose.yaw + 2 * half};
    }
    if (b->t - a.t > gap_) {return std::nullopt;}
    double f = dt / (b->t - a.t);
    return Pose{a.pose.xy + f * (b->pose.xy - a.pose.xy),
      a.pose.yaw + f * std::remainder(b->pose.yaw - a.pose.yaw, 2 * M_PI)};
  }

  bool correct(const Scan & s, double span)
  {
    if (s.header.frame_id != laser_ || !(span > 0 && span < buffer_time_) ||
      !(s.angle_increment > 0) ||
      (!s.intensities.empty() && s.intensities.size() != s.ranges.size()))
    {return false;}
    Pose mount;
    try {
      const auto tr = tf_.lookupTransform(base_, laser_, tf2::TimePointZero).transform;
      mount = {{tr.translation.x, tr.translation.y}, yaw(tr.rotation)};
    } catch (const tf2::TransformException &) {return false;}
    if (s.header.stamp.sec < 0 || rclcpp::Time(s.header.stamp).seconds() + offset_ < 0) {
      return false;
    }
    const auto start = rclcpp::Time(s.header.stamp) + rclcpp::Duration::from_seconds(offset_);
    auto ref = poseAt(start.seconds() + reference_ * span);
    if (!ref) {return false;}
    const Point origin = ref->xy + std::polar(1., ref->yaw) * mount.xy;
    const Point inverse = std::polar(1., -ref->yaw - mount.yaw);
    Scan out = s;
    // The wheel clock offset affects pose lookup only. TF consumers need the
    // actual acquisition time of the reference ray on the lidar clock.
    out.header.stamp = rclcpp::Time(s.header.stamp) +
      rclcpp::Duration::from_seconds(reference_ * span);
    out.time_increment = 0;
    std::fill(out.ranges.begin(), out.ranges.end(), std::numeric_limits<float>::quiet_NaN());
    std::fill(out.intensities.begin(), out.intensities.end(), 0);
    // Keep the nearest return per bin, then refine its range at the bin centre
    // only when two adjacent measured rays bracket it on a continuous surface.
    struct Ray {double bin, range; size_t index;};
    std::vector<Ray> rays;
    rays.reserve(s.ranges.size());
    for (size_t i = 0; i < s.ranges.size(); ++i) {
      // X4 inverted mode reverses acquisition order. Phase is in revolutions.
      double f = double(reverse_ ? s.ranges.size() - 1 - i : i) / (s.ranges.size() - 1);
      if (phase_ != 0) {f = std::fmod(f + phase_, 1.);}
      auto p = poseAt(start.seconds() + span * f);
      if (!p || !std::isfinite(p->yaw) || !std::isfinite(std::abs(p->xy))) {return false;}
      double r = s.ranges[i];
      if (!std::isfinite(r) || r < s.range_min || r > s.range_max) {continue;}
      double angle = s.angle_min + double(i) * s.angle_increment;
      Point pt = (p->xy - origin + std::polar(1., p->yaw) *
        (mount.xy + std::polar(r, angle + mount.yaw))) * inverse;
      double range = std::abs(pt);
      if (!(range >= s.range_min && range <= s.range_max)) {continue;}
      // Unwrap near the original ray to retain both endpoints of a full scan.
      double a = angle + std::remainder(std::arg(pt) - angle, 2 * M_PI);
      if (a < s.angle_min - s.angle_increment / 2) {a += 2 * M_PI;}
      if (a > s.angle_max + s.angle_increment / 2) {a -= 2 * M_PI;}
      double bin = (a - s.angle_min) / s.angle_increment;
      rays.push_back({bin, range, i});
      auto j = std::lround(bin);
      if (j < 0 || size_t(j) >= out.ranges.size()) {continue;}
      if (!std::isfinite(out.ranges[j]) || range < out.ranges[j]) {
        out.ranges[j] = range;
        if (!out.intensities.empty()) {out.intensities[j] = s.intensities[i];}
      }
    }
    for (size_t k = 1; k < rays.size(); ++k) {
      const auto & a = rays[k - 1];
      const auto & b = rays[k];
      if (b.index != a.index + 1 || b.bin <= a.bin || b.bin - a.bin > 1.5 ||
        std::abs(a.range - b.range) > 0.04 + 0.03 * std::min(a.range, b.range)) {continue;}
      double j = std::ceil(a.bin);
      if (j < 0 || j >= out.ranges.size() || j > b.bin) {continue;}
      auto & r = out.ranges[size_t(j)];
      if (r == float(a.range) || r == float(b.range)) {
        r = a.range + (b.range - a.range) * (j - a.bin) / (b.bin - a.bin);
      }
    }
    output_->publish(out);
    return true;
  }

  void passthrough(const Scan & scan)
  {
    output_->publish(scan);
  }

  void flush()
  {
    while (!pending_.empty()) {
      const auto & [scan, deadline] = pending_.front();
      double span = (double(scan->ranges.size()) - 1) * scan->time_increment;
      double end = scan->header.stamp.sec + scan->header.stamp.nanosec * 1e-9 + offset_ + span;
      if (disable_ && slipping_) {
        passthrough(*scan);
      } else {
        if (pending_.size() < 5 && now().seconds() < deadline &&
          (history_.empty() || history_.back().t < end)) {return;}
        if (!correct(*scan, span)) {
          RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
            "Cannot deskew scan: check timing, wheel coverage and laser TF");
          if (passthrough_) {passthrough(*scan);}
        }
      }
      pending_.pop_front();
    }
  }
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<Deskew>());
  rclcpp::shutdown();
  return 0;
}
