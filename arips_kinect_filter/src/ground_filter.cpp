#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <pcl/segmentation/sac_segmentation.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_broadcaster.hpp>
#include <tf2_ros/transform_listener.hpp>

#include "cloud_filter.hpp"

namespace
{
using Message = sensor_msgs::msg::PointCloud2;
using Polygon = std::vector<Eigen::Vector2f>;
// Inflation of the footprint polygon, for this filter only.
constexpr float padding = 0.04f;
constexpr float padding2 = padding * padding;
constexpr double max_tilt = 5.0 * M_PI / 180.0;
constexpr double min_normal_z = 0.9961946980917455;  // cos(5 deg)
static_assert(sizeof(Eigen::Vector3f) == 3 * sizeof(float));

// A point is in the padded polygon if inside it or within padding of any segment.
bool masked(const Polygon & polygon, const Eigen::Vector2f & p)
{
  bool inside = false;
  auto a = polygon.back();
  for (const auto & b : polygon) {
    const Eigen::Vector2f edge = b - a;
    const Eigen::Vector2f delta = p - a;
    const float len2 = edge.squaredNorm();
    if (len2 > 0.0f) {
      const float t = std::clamp(delta.dot(edge) / len2, 0.0f, 1.0f);
      if ((delta - t * edge).squaredNorm() <= padding2) {
        return true;
      }
    }
    if ((a.y() > p.y()) != (b.y() > p.y()) &&
      delta.x() < edge.x() * delta.y() / edge.y())
    {
      inside = !inside;
    }
    a = b;
  }
  return inside;
}

void initCloudMessage(Message & msg)
{
  msg.height = 1;
  msg.is_bigendian = (std::endian::native == std::endian::big);
  msg.point_step = sizeof(Eigen::Vector3f);
  msg.is_dense = true;
  msg.fields.resize(3);
  for (int i = 0; i < 3; ++i) {
    msg.fields[i].name = std::string(1, "xyz"[i]);
    msg.fields[i].offset = i * sizeof(float);
    msg.fields[i].datatype = sensor_msgs::msg::PointField::FLOAT32;
    msg.fields[i].count = 1;
  }
}

void packCloud(
  Message & msg,
  const std::vector<Eigen::Vector3f> & points,
  const std_msgs::msg::Header & header)
{
  msg.header = header;
  msg.width = static_cast<uint32_t>(points.size());
  msg.row_step = msg.width * msg.point_step;
  msg.data.resize(msg.row_step);
  if (!points.empty()) {
    std::memcpy(msg.data.data(), points.data(), msg.row_step);
  }
}

std::optional<Eigen::Vector4d> refinePlane(
  const std::vector<Eigen::Vector3f> & floor,
  Eigen::Vector4d coeff,
  int max_iterations)
{
  constexpr size_t min_points = 100;
  if (floor.size() < min_points) {
    return std::nullopt;
  }
  for (int iteration = 0; iteration < max_iterations; ++iteration) {
    const float nx = static_cast<float>(coeff.x());
    const float ny = static_cast<float>(coeff.y());
    const float nz = static_cast<float>(coeff.z());
    const float d = static_cast<float>(coeff.w());

    size_t count = 0;
    double sx = 0, sy = 0, sz = 0;
    double sxx = 0, sxy = 0, sxz = 0, syy = 0, syz = 0, szz = 0;
    for (const auto & p : floor) {
      if (std::abs(nx * p.x() + ny * p.y() + nz * p.z() + d) < 0.035f) {
        const double x = p.x(), y = p.y(), z = p.z();
        ++count;
        sx += x;
        sy += y;
        sz += z;
        sxx += x * x;
        sxy += x * y;
        sxz += x * z;
        syy += y * y;
        syz += y * z;
        szz += z * z;
      }
    }
    if (count < min_points || count * 2 < floor.size()) {
      return std::nullopt;
    }
    const double inv_n = 1.0 / static_cast<double>(count);
    const double mx = sx * inv_n, my = sy * inv_n, mz = sz * inv_n;
    Eigen::Matrix3d cov;
    cov(0, 0) = sxx * inv_n - mx * mx;
    cov(0, 1) = cov(1, 0) = sxy * inv_n - mx * my;
    cov(0, 2) = cov(2, 0) = sxz * inv_n - mx * mz;
    cov(1, 1) = syy * inv_n - my * my;
    cov(1, 2) = cov(2, 1) = syz * inv_n - my * mz;
    cov(2, 2) = szz * inv_n - mz * mz;

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> axes(cov);
    // Require at least 10 cm standard deviation along both floor axes.
    if (axes.info() != Eigen::Success || axes.eigenvalues()[1] < 0.01) {
      return std::nullopt;
    }
    const Eigen::Vector4d previous = coeff;
    Eigen::Vector3d normal = axes.eigenvectors().col(0);
    if (normal.z() < 0.0) {
      normal = -normal;
    }
    coeff.head<3>() = normal;
    coeff.w() = -(normal.x() * mx + normal.y() * my + normal.z() * mz);
    if ((coeff - previous).norm() < 1e-5) {
      break;
    }
  }
  if (!coeff.allFinite() || coeff.z() < min_normal_z) {
    return std::nullopt;
  }
  return coeff;
}

std::optional<Eigen::Vector4d> ransacPlane(const std::vector<Eigen::Vector3f> & floor)
{
  constexpr size_t min_points = 100;
  if (floor.size() < min_points) {
    return std::nullopt;
  }
  auto cloud = pcl::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
  cloud->reserve(floor.size());
  for (const auto & p : floor) {
    cloud->emplace_back(p.x(), p.y(), p.z());
  }
  pcl::SACSegmentation<pcl::PointXYZ> fit;
  fit.setModelType(pcl::SACMODEL_PERPENDICULAR_PLANE);
  fit.setAxis(Eigen::Vector3f::UnitZ());
  fit.setEpsAngle(max_tilt);
  fit.setMethodType(pcl::SAC_RANSAC);
  fit.setDistanceThreshold(0.015);
  fit.setOptimizeCoefficients(true);
  fit.setInputCloud(cloud);
  pcl::PointIndices inliers;
  pcl::ModelCoefficients plane;
  fit.segment(inliers, plane);
  if (plane.values.size() != 4 || inliers.indices.size() < min_points ||
    inliers.indices.size() * 2 < floor.size())
  {
    return std::nullopt;
  }
  Eigen::Vector4d coeff = Eigen::Map<Eigen::Vector4f>(plane.values.data()).cast<double>();
  coeff /= std::copysign(coeff.head<3>().norm(), coeff.z());
  return refinePlane(floor, coeff, 8);
}

std::optional<Eigen::Isometry3d> applyPlaneCorrection(
  const Eigen::Vector4d & coeff,
  const Eigen::Isometry3d & camera)
{
  const Eigen::Vector3d n = coeff.head<3>();
  const double height = n.dot(camera.translation()) + coeff.w();
  if (std::abs(height - camera.translation().z()) > 0.08) {
    return std::nullopt;
  }
  // For ZYX angles the last row is [-sin(p), cos(p)sin(r), cos(p)cos(r)].
  // Set it to n^T R so corrected z equals signed distance for every point.
  const Eigen::Vector3d up = camera.linear().transpose() * n;
  const double roll = std::atan2(up.y(), up.z());
  const double pitch = std::atan2(-up.x(), std::hypot(up.y(), up.z()));
  const double yaw = std::atan2(camera(1, 0), camera(0, 0));
  auto result = camera;
  result.linear() = (
    Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
    Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
    Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX())).toRotationMatrix();
  result.translation().z() = height;
  return result;
}

class GroundFilter : public rclcpp::Node
{
public:
  GroundFilter()
  : Node("ground_filter"), buffer_(get_clock()), listener_(buffer_), broadcaster_(*this)
  {
    filter_ = std::make_unique<arips::CloudFilter>(arips::FilterSettings{
      static_cast<float>(declare_parameter("filter_limit_min", 0.1)),
      static_cast<float>(declare_parameter("filter_limit_max", 2.0)),
      static_cast<float>(declare_parameter("xy_limit", 2.5)),
      static_cast<float>(declare_parameter("leaf_size", 0.03)),
      static_cast<int>(declare_parameter("input_stride", 2)),
      static_cast<int>(declare_parameter("min_voxel_points", 1)),
      static_cast<int>(declare_parameter("min_neighbor_voxels", 4))});
    frame_stride_ = static_cast<int>(declare_parameter("frame_stride", 2));
    if (frame_stride_ < 1) {
      throw std::invalid_argument("frame_stride must be >= 1");
    }
    max_height_ = static_cast<float>(declare_parameter("max_height", 1.2));
    profile_ = declare_parameter("profile", false);
    footprint_frame_ = declare_parameter<std::string>("footprint_frame");
    const auto xy = declare_parameter<std::vector<double>>("footprint");
    if (xy.size() < 6 || xy.size() % 2 != 0) {
      throw std::invalid_argument("footprint requires at least three x,y pairs");
    }
    for (size_t i = 0; i < xy.size(); i += 2) {
      footprint_.emplace_back(xy[i], xy[i + 1], 0.0);
    }
    initCloudMessage(filtered_msg_);
    initCloudMessage(result_);
    filtered_ = create_publisher<Message>("/kinect/points2_filtered", 1);
    output_ = create_publisher<Message>("/kinect/points2_corrected", 1);
    input_ = create_subscription<Message>(
      "/kinect/points2", rclcpp::SensorDataQoS().keep_last(1),
      [this](Message::ConstSharedPtr msg) {process(*msg);});
  }

private:
  void process(const Message & msg)
  {
    if (frame_count_++ % static_cast<uint64_t>(frame_stride_) != 0) {
      return;
    }
    if (msg.header.frame_id != "depth_camera_link") {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Expected depth_camera_link input");
      return;
    }
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    try {
      filter_->filter(msg, filtered_points_);
    } catch (const std::invalid_argument & e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "%s", e.what());
      return;
    }
    const auto filtered_time = Clock::now();
    if (filtered_->get_subscription_count()) {
      packCloud(filtered_msg_, filtered_points_, msg.header);
      filtered_->publish(filtered_msg_);
    }
    const auto published = Clock::now();

    Eigen::Isometry3d camera;
    Polygon polygon;
    polygon.reserve(footprint_.size());
    try {
      const rclcpp::Time stamp(msg.header.stamp);
      camera = tf2::transformToEigen(buffer_.lookupTransform(
        "base_link", msg.header.frame_id, stamp, rclcpp::Duration::from_seconds(0.2)));
      const auto base_from_footprint = tf2::transformToEigen(
        buffer_.lookupTransform("base_link", footprint_frame_, stamp));
      for (const auto & vertex : footprint_) {
        polygon.push_back((base_from_footprint * vertex).head<2>().cast<float>());
      }
    } catch (const tf2::TransformException & e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "%s", e.what());
      return;
    }
    const auto transformed = Clock::now();

    Eigen::AlignedBox2f bounds;
    for (const auto & v : polygon) {
      bounds.extend(v);
    }
    bounds.min().array() -= padding;
    bounds.max().array() += padding;
    const auto inside = [&](const Eigen::Vector3f & p) {
        const Eigen::Vector2f xy = p.head<2>();
        return bounds.contains(xy) && masked(polygon, xy);
      };

    const Eigen::Isometry3f camera_f = camera.cast<float>();
    floor_.clear();
    kept_.clear();
    kept_.reserve(filtered_points_.size());
    for (const auto & raw : filtered_points_) {
      const Eigen::Vector3f base = camera_f * raw;
      if (!inside(base)) {
        kept_.push_back(raw);
        if (std::abs(base.z()) <= 0.10f) {
          floor_.push_back(base);
        }
      }
    }

    bool used_ransac = false;
    std::optional<Eigen::Vector4d> plane;
    if (last_plane_) {
      plane = refinePlane(floor_, *last_plane_, 4);
    }
    if (!plane) {
      used_ransac = true;
      plane = ransacPlane(floor_);
    }
    std::optional<Eigen::Isometry3d> corrected;
    if (plane) {
      corrected = applyPlaneCorrection(*plane, camera);
    }
    if (!corrected) {
      last_plane_.reset();
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "No reliable floor; skipping cloud");
      return;
    }
    last_plane_ = plane;
    const auto fitted = Clock::now();

    auto tf = tf2::eigenToTransform(*corrected);
    tf.header.stamp = msg.header.stamp;
    tf.header.frame_id = "base_link";
    tf.child_frame_id = "depth_camera_link_corrected";
    broadcaster_.sendTransform(tf);

    const Eigen::Isometry3f corrected_f = corrected->cast<float>();
    output_points_.clear();
    output_points_.reserve(kept_.size());
    for (const auto & raw : kept_) {
      const Eigen::Vector3f base = corrected_f * raw;
      if (base.z() <= max_height_ && !inside(base)) {
        output_points_.push_back(base);
      }
    }
    packCloud(result_, output_points_, tf.header);
    output_->publish(result_);

    if (profile_) {
      const auto ms = [](auto a, auto b) {
          return std::chrono::duration<double, std::milli>(b - a).count();
        };
      const auto end = Clock::now();
      RCLCPP_INFO(get_logger(),
        "ms filter=%.3f filtered_pub=%.3f tf=%.3f floor=%.3f output=%.3f total=%.3f ransac=%d",
        ms(start, filtered_time), ms(filtered_time, published), ms(published, transformed),
        ms(transformed, fitted), ms(fitted, end), ms(start, end), int(used_ransac));
    }
  }

  std::unique_ptr<arips::CloudFilter> filter_;
  int frame_stride_;
  uint64_t frame_count_{0};
  float max_height_;  // Above the corrected floor, in metres.
  bool profile_;
  std::optional<Eigen::Vector4d> last_plane_;
  std::vector<Eigen::Vector3f> filtered_points_, floor_, kept_, output_points_;
  Message filtered_msg_, result_;
  rclcpp::Publisher<Message>::SharedPtr filtered_;
  tf2_ros::Buffer buffer_;
  tf2_ros::TransformListener listener_;
  tf2_ros::TransformBroadcaster broadcaster_;
  std::string footprint_frame_;
  std::vector<Eigen::Vector3d> footprint_;
  rclcpp::Publisher<Message>::SharedPtr output_;
  rclcpp::Subscription<Message>::SharedPtr input_;
};
}  // namespace

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<GroundFilter>());
  rclcpp::shutdown();
}
