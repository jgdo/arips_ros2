#include "arips_nav2_costmap_plugins/line_rasterizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace arips_nav2_costmap_plugins
{

bool clip_segment(
  double x0, double y0,
  double x1, double y1,
  double min_x, double min_y,
  double max_x, double max_y,
  double & clipped_x0, double & clipped_y0,
  double & clipped_x1, double & clipped_y1)
{
  if (!std::isfinite(x0) || !std::isfinite(y0) ||
    !std::isfinite(x1) || !std::isfinite(y1) ||
    !std::isfinite(min_x) || !std::isfinite(min_y) ||
    !std::isfinite(max_x) || !std::isfinite(max_y))
  {
    return false;
  }

  if (min_x > max_x || min_y > max_y) {
    return false;
  }

  const double dx = x1 - x0;
  const double dy = y1 - y0;
  double lower = 0.0;
  double upper = 1.0;

  const std::array<std::pair<double, double>, 4> limits = {{
    {-dx, x0 - min_x},
    {dx, max_x - x0},
    {-dy, y0 - min_y},
    {dy, max_y - y0},
  }};

  for (const auto & [coefficient, value] : limits) {
    if (coefficient == 0.0) {
      if (value < 0.0) {
        return false;
      }
      continue;
    }
    const double parameter = value / coefficient;
    if (coefficient < 0.0) {
      lower = std::max(lower, parameter);
    } else {
      upper = std::min(upper, parameter);
    }
    if (lower > upper) {
      return false;
    }
  }

  clipped_x0 = x0 + lower * dx;
  clipped_y0 = y0 + lower * dy;
  clipped_x1 = x0 + upper * dx;
  clipped_y1 = y0 + upper * dy;
  return true;
}

void bresenham_line(
  int x0, int y0,
  int x1, int y1,
  const std::function<void(int, int)> & visit)
{
  const int delta_x = std::abs(x1 - x0);
  const int step_x = (x0 < x1) ? 1 : -1;
  const int delta_y = -std::abs(y1 - y0);
  const int step_y = (y0 < y1) ? 1 : -1;
  int error = delta_x + delta_y;

  while (true) {
    visit(x0, y0);
    if (x0 == x1 && y0 == y1) {
      return;
    }
    const int doubled_error = 2 * error;
    if (doubled_error >= delta_y) {
      error += delta_y;
      x0 += step_x;
    }
    if (doubled_error <= delta_x) {
      error += delta_x;
      y0 += step_y;
    }
  }
}

void rasterize_segment_to_costmap(
  nav2_costmap_2d::Costmap2D & master_grid,
  double world_x0, double world_y0,
  double world_x1, double world_y1,
  int min_i, int min_j,
  int max_i, int max_j,
  double thickness_m,
  unsigned char cost)
{
  const double resolution = master_grid.getResolution();
  if (resolution <= 0.0 || !std::isfinite(resolution)) {
    return;
  }

  const int size_x = static_cast<int>(master_grid.getSizeInCellsX());
  const int size_y = static_cast<int>(master_grid.getSizeInCellsY());
  if (size_x <= 0 || size_y <= 0) {
    return;
  }

  const int win_min_i = std::max(0, min_i);
  const int win_min_j = std::max(0, min_j);
  const int win_max_i = std::min(size_x, max_i);
  const int win_max_j = std::min(size_y, max_j);
  if (win_min_i >= win_max_i || win_min_j >= win_max_j) {
    return;
  }

  // Convert world coordinates to continuous cell-center coordinates so lround matches
  // Costmap2D::worldToMap (floor((w - origin) / resolution)).
  const double origin_x = master_grid.getOriginX();
  const double origin_y = master_grid.getOriginY();
  const double cell_x0 = (world_x0 - origin_x) / resolution - 0.5;
  const double cell_y0 = (world_y0 - origin_y) / resolution - 0.5;
  const double cell_x1 = (world_x1 - origin_x) / resolution - 0.5;
  const double cell_y1 = (world_y1 - origin_y) / resolution - 0.5;

  const bool use_thickness = std::isfinite(thickness_m) && thickness_m > 0.0;
  const double half_width_cells = use_thickness ? (0.5 * thickness_m / resolution) : 0.0;
  const int radius_cells = use_thickness ? static_cast<int>(std::ceil(half_width_cells)) : 0;
  const double radius_sq = half_width_cells * half_width_cells;

  // Expand the clipping box by radius_cells so thick segments whose centerline lies just
  // outside the update window still stamp their overlapping disk cells inside the window.
  double clipped_x0 = 0.0;
  double clipped_y0 = 0.0;
  double clipped_x1 = 0.0;
  double clipped_y1 = 0.0;
  if (!clip_segment(
      cell_x0, cell_y0, cell_x1, cell_y1,
      static_cast<double>(win_min_i - radius_cells),
      static_cast<double>(win_min_j - radius_cells),
      static_cast<double>(win_max_i - 1 + radius_cells),
      static_cast<double>(win_max_j - 1 + radius_cells),
      clipped_x0, clipped_y0, clipped_x1, clipped_y1))
  {
    return;
  }

  const int start_i = static_cast<int>(std::lround(clipped_x0));
  const int start_j = static_cast<int>(std::lround(clipped_y0));
  const int end_i = static_cast<int>(std::lround(clipped_x1));
  const int end_j = static_cast<int>(std::lround(clipped_y1));

  if (!use_thickness) {
    bresenham_line(
      start_i, start_j, end_i, end_j,
      [&master_grid, win_min_i, win_min_j, win_max_i, win_max_j, cost](int cx, int cy) {
        if (cx >= win_min_i && cx < win_max_i && cy >= win_min_j && cy < win_max_j) {
          master_grid.setCost(
            static_cast<unsigned int>(cx),
            static_cast<unsigned int>(cy),
            cost);
        }
      });
  } else {
    bresenham_line(
      start_i, start_j, end_i, end_j,
      [&master_grid, win_min_i, win_min_j, win_max_i, win_max_j,
      radius_cells, radius_sq, cost](int cx, int cy) {
        for (int oy = -radius_cells; oy <= radius_cells; ++oy) {
          const int ny = cy + oy;
          if (ny < win_min_j || ny >= win_max_j) {
            continue;
          }
          for (int ox = -radius_cells; ox <= radius_cells; ++ox) {
            if (static_cast<double>(ox * ox + oy * oy) > radius_sq) {
              continue;
            }
            const int nx = cx + ox;
            if (nx < win_min_i || nx >= win_max_i) {
              continue;
            }
            master_grid.setCost(
              static_cast<unsigned int>(nx),
              static_cast<unsigned int>(ny),
              cost);
          }
        }
      });
  }
}

}  // namespace arips_nav2_costmap_plugins
