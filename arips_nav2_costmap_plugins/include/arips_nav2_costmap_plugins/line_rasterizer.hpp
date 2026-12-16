#ifndef ARIPS_NAV2_COSTMAP_PLUGINS__LINE_RASTERIZER_HPP_
#define ARIPS_NAV2_COSTMAP_PLUGINS__LINE_RASTERIZER_HPP_

#include <functional>

#include "nav2_costmap_2d/costmap_2d.hpp"

namespace arips_nav2_costmap_plugins
{

/**
 * @brief Clip a 2D line segment to an axis-aligned inclusive box using Liang-Barsky.
 *
 * @return true if the segment intersects the box, false if completely outside or non-finite.
 */
bool clip_segment(
  double x0, double y0,
  double x1, double y1,
  double min_x, double min_y,
  double max_x, double max_y,
  double & clipped_x0, double & clipped_y0,
  double & clipped_x1, double & clipped_y1);

/**
 * @brief Iterate over integer grid cells along a Bresenham line from (x0, y0) to (x1, y1).
 */
void bresenham_line(
  int x0, int y0,
  int x1, int y1,
  const std::function<void(int, int)> & visit);

/**
 * @brief Clip and rasterize a world-space line segment into a Costmap2D update window.
 *
 * The update window [min_i, max_i) x [min_j, max_j) is half-open (matching Nav2 updateCosts).
 * Coordinates are clipped in continuous cell space prior to integer rounding so segments far
 * outside a rolling window never overflow or waste iterations.
 *
 * When thickness_m <= 0.0, a 1-cell Bresenham line is drawn.
 * When thickness_m > 0.0, each Bresenham cell is thickened by a circular disk of radius
 * thickness_m / 2.0.
 */
void rasterize_segment_to_costmap(
  nav2_costmap_2d::Costmap2D & master_grid,
  double world_x0, double world_y0,
  double world_x1, double world_y1,
  int min_i, int min_j,
  int max_i, int max_j,
  double thickness_m,
  unsigned char cost);

}  // namespace arips_nav2_costmap_plugins

#endif  // ARIPS_NAV2_COSTMAP_PLUGINS__LINE_RASTERIZER_HPP_
