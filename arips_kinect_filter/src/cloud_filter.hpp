#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <sensor_msgs/msg/point_cloud2.hpp>

namespace arips
{
struct FilterSettings
{
  float near;
  float far;
  float xy_limit;
  float leaf;
  int input_stride;
  int min_voxel_points;
  int min_neighbor_voxels;
};

class CloudFilter
{
  struct RawPoint
  {
    float x, y, z;
  };
  static_assert(sizeof(RawPoint) == 3 * sizeof(float));

  struct Voxel
  {
    float x, y, z;
    int count;
    int id;
  };

public:
  explicit CloudFilter(FilterSettings settings)
  : config_(settings)
  {
    if (!(settings.near >= 0.0f && settings.near < settings.far && settings.far <= 10.0f &&
      settings.xy_limit > 0.0f && settings.xy_limit <= 10.0f &&
      settings.leaf >= 0.005f && settings.leaf <= 1.0f &&
      settings.input_stride >= 1 && settings.input_stride <= 8 &&
      settings.min_voxel_points >= 1 &&
      settings.min_neighbor_voxels >= 0 && settings.min_neighbor_voxels <= 26))
    {
      throw std::invalid_argument("Invalid Kinect filter parameters");
    }

    inv_leaf_ = 1.0f / config_.leaf;
    // Align grid origins to multiples of leaf and pad by one cell on every side
    // so 3x3x3 neighbor lookups never need bounds checks.
    const int min_xy = static_cast<int>(std::floor(-config_.xy_limit * inv_leaf_)) - 1;
    const int max_xy = static_cast<int>(std::floor(config_.xy_limit * inv_leaf_)) + 1;
    const int min_z = static_cast<int>(std::floor(config_.near * inv_leaf_)) - 1;
    const int max_z = static_cast<int>(std::floor(config_.far * inv_leaf_)) + 1;
    ox_ = min_xy * config_.leaf;
    oy_ = min_xy * config_.leaf;
    oz_ = min_z * config_.leaf;
    nx_ = max_xy - min_xy + 2;
    ny_ = nx_;
    nz_ = max_z - min_z + 2;
    const size_t total_cells = static_cast<size_t>(nx_) * ny_ * nz_;
    if (total_cells > 16 * 1024 * 1024) {
      throw std::invalid_argument("Kinect grid exceeds 16M cells");
    }
    slots_.assign(total_cells, -1);

    int k = 0;
    for (int dz = -1; dz <= 1; ++dz) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          if (dx != 0 || dy != 0 || dz != 0) {
            neighbor_offsets_[k++] = (dz * ny_ + dy) * nx_ + dx;
          }
        }
      }
    }
  }

  void filter(
    const sensor_msgs::msg::PointCloud2 & msg,
    std::vector<Eigen::Vector3f> & output)
  {
    output.clear();
    voxels_.clear();
    if (!msg.width || !msg.height) {
      return;
    }
    if (msg.fields.size() < 3 ||
      msg.is_bigendian != (std::endian::native == std::endian::big) ||
      msg.point_step < sizeof(RawPoint) ||
      static_cast<size_t>(msg.width) * msg.point_step > msg.row_step ||
      static_cast<size_t>(msg.height) * msg.row_step > msg.data.size())
    {
      throw std::invalid_argument("Invalid Kinect PointCloud2 layout");
    }
    for (int i = 0; i < 3; ++i) {
      const auto & field = msg.fields[i];
      if (field.name != std::string(1, "xyz"[i]) ||
        field.offset != i * sizeof(float) ||
        field.datatype != sensor_msgs::msg::PointField::FLOAT32 ||
        field.count != 1)
      {
        throw std::invalid_argument("Expected Kinect float32 XYZ fields at offsets 0,4,8");
      }
    }

    const size_t stride = (msg.height > 1) ? static_cast<size_t>(config_.input_stride) : 1;
    const size_t step = stride * msg.point_step;
    const float near = config_.near;
    const float far = config_.far;
    const float xy_limit = config_.xy_limit;
    const float inv_leaf = inv_leaf_;
    const float ox = ox_, oy = oy_, oz = oz_;
    const int nx = nx_, ny = ny_;
    int32_t * const slots = slots_.data();

    for (size_t y = 0; y < msg.height; y += stride) {
      const uint8_t * ptr = msg.data.data() + y * msg.row_step;
      for (size_t x = 0; x < msg.width; x += stride, ptr += step) {
        RawPoint p;
        std::memcpy(&p, ptr, sizeof(p));
        if (!(p.z >= near && p.z <= far &&
          std::abs(p.x) <= xy_limit && std::abs(p.y) <= xy_limit))
        {
          continue;
        }
        const int ix = static_cast<int>((p.x - ox) * inv_leaf);
        const int iy = static_cast<int>((p.y - oy) * inv_leaf);
        const int iz = static_cast<int>((p.z - oz) * inv_leaf);
        const int id = (iz * ny + iy) * nx + ix;
        int32_t & slot = slots[id];
        if (slot < 0) {
          slot = static_cast<int32_t>(voxels_.size());
          voxels_.push_back({p.x, p.y, p.z, 1, id});
        } else {
          auto & v = voxels_[slot];
          v.x += p.x;
          v.y += p.y;
          v.z += p.z;
          ++v.count;
        }
      }
    }

    output.reserve(voxels_.size());
    const int min_pts = config_.min_voxel_points;
    const int min_nbrs = config_.min_neighbor_voxels;
    for (const auto & v : voxels_) {
      if (v.count < min_pts) {
        continue;
      }
      if (min_nbrs > 0) {
        int nbrs = 0;
        for (int off : neighbor_offsets_) {
          if (slots[v.id + off] >= 0 && ++nbrs >= min_nbrs) {
            break;
          }
        }
        if (nbrs < min_nbrs) {
          continue;
        }
      }
      const float inv = 1.0f / static_cast<float>(v.count);
      output.emplace_back(v.x * inv, v.y * inv, v.z * inv);
    }

    for (const auto & v : voxels_) {
      slots[v.id] = -1;
    }
  }

private:
  FilterSettings config_;
  float inv_leaf_;
  float ox_, oy_, oz_;
  int nx_, ny_, nz_;
  std::array<int, 26> neighbor_offsets_;
  std::vector<int32_t> slots_;
  std::vector<Voxel> voxels_;
};
}  // namespace arips
