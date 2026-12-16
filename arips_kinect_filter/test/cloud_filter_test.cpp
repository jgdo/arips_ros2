#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include "cloud_filter.hpp"

namespace
{
using XYZ = std::array<float, 3>;
using Message = sensor_msgs::msg::PointCloud2;

Message message(const std::vector<XYZ> & points, uint32_t width = 0, uint32_t height = 1)
{
  Message msg;
  msg.height = height;
  msg.width = width ? width : static_cast<uint32_t>(points.size());
  msg.point_step = 16;
  msg.row_step = msg.width * msg.point_step;
  msg.data.resize(static_cast<size_t>(msg.height) * msg.row_step);
  for (int i = 0; i < 3; ++i) {
    auto & field = msg.fields.emplace_back();
    field.name = std::string(1, "xyz"[i]);
    field.datatype = sensor_msgs::msg::PointField::FLOAT32;
    field.offset = 4 * i;
    field.count = 1;
  }
  for (size_t i = 0; i < points.size(); ++i) {
    std::memcpy(msg.data.data() + i * msg.point_step, points[i].data(), sizeof(XYZ));
  }
  return msg;
}

TEST(CloudFilter, CentroidsInvalidDepthAndReuse)
{
  arips::CloudFilter filter({0.1f, 2.0f, 2.5f, 0.03f, 2, 2, 0});
  std::vector<Eigen::Vector3f> out;
  auto input = message({
    {-0.01f, 0, 1}, {-0.02f, 0, 1}, {0.01f, 0, 1}, {0.02f, 0, 1},
    {0.1f, 0, 1}, {0, 0, 3}, {0, 0, 3},
    {3.0f, 0, 1}, {3.0f, 0, 1},
    {0, 0, std::numeric_limits<float>::quiet_NaN()}});
  for (int i = 0; i < 2; ++i) {
    filter.filter(input, out);
    ASSERT_EQ(out.size(), 2u);
    std::sort(out.begin(), out.end(), [](const auto & a, const auto & b) {return a.x() < b.x();});
    EXPECT_FLOAT_EQ(out[0].x(), -0.015f);
    EXPECT_FLOAT_EQ(out[1].x(), 0.015f);
    filter.filter(Message{}, out);
    EXPECT_TRUE(out.empty());
  }
  input.data.pop_back();
  EXPECT_THROW(filter.filter(input, out), std::invalid_argument);
}

TEST(CloudFilter, OrganizedStrideAndNeighborRejection)
{
  // 4x4 organized grid: stride=2 reads (0,0), (2,0), (0,2), (2,2) -> 4 voxels.
  // Place a 3x3 cluster of 9 voxels in a 6x6 organized grid + 1 isolated outlier.
  constexpr uint32_t W = 8, H = 6;
  std::vector<XYZ> grid(W * H, {0, 0, std::numeric_limits<float>::quiet_NaN()});
  for (int gy = 0; gy < 3; ++gy) {
    for (int gx = 0; gx < 3; ++gx) {
      grid[(gy * 2) * W + (gx * 2)] = {0.03f * (gx + 0.5f), 0.03f * (gy + 0.5f), 1.0f};
    }
  }
  // Isolated outlier at x=1.0 (0 neighbors), and a point on an odd pixel skipped by stride=2.
  grid[0 * W + 6] = {1.0f, 0.0f, 1.0f};
  grid[1 * W + 1] = {1.5f, 0.0f, 1.0f};

  // In a 3x3 planar patch, corners have 3 neighbors, edges have 5, center has 8.
  arips::CloudFilter keep_patch({0.1f, 2.0f, 2.5f, 0.03f, 2, 1, 3});
  std::vector<Eigen::Vector3f> out;
  keep_patch.filter(message(grid, W, H), out);
  EXPECT_EQ(out.size(), 9u);

  arips::CloudFilter strict_patch({0.1f, 2.0f, 2.5f, 0.03f, 2, 1, 5});
  strict_patch.filter(message(grid, W, H), out);
  EXPECT_EQ(out.size(), 5u);  // 4 edges + 1 center
}
}  // namespace
