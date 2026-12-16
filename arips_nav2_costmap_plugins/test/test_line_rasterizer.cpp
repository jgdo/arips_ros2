#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "arips_nav2_costmap_plugins/line_rasterizer.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_costmap_2d/costmap_2d.hpp"

using arips_nav2_costmap_plugins::bresenham_line;
using arips_nav2_costmap_plugins::clip_segment;
using arips_nav2_costmap_plugins::rasterize_segment_to_costmap;

namespace
{

int count_cost(const nav2_costmap_2d::Costmap2D & grid, unsigned char target_cost)
{
  int count = 0;
  for (unsigned int my = 0; my < grid.getSizeInCellsY(); ++my) {
    for (unsigned int mx = 0; mx < grid.getSizeInCellsX(); ++mx) {
      if (grid.getCost(mx, my) == target_cost) {
        ++count;
      }
    }
  }
  return count;
}

}  // namespace

TEST(LineRasterizerTest, ClipSegmentFullyInside)
{
  double cx0 = 0.0, cy0 = 0.0, cx1 = 0.0, cy1 = 0.0;
  EXPECT_TRUE(clip_segment(2.0, 3.0, 7.0, 8.0, 0.0, 0.0, 10.0, 10.0, cx0, cy0, cx1, cy1));
  EXPECT_DOUBLE_EQ(cx0, 2.0);
  EXPECT_DOUBLE_EQ(cy0, 3.0);
  EXPECT_DOUBLE_EQ(cx1, 7.0);
  EXPECT_DOUBLE_EQ(cy1, 8.0);
}

TEST(LineRasterizerTest, ClipSegmentPartiallyOutside)
{
  double cx0 = 0.0, cy0 = 0.0, cx1 = 0.0, cy1 = 0.0;
  EXPECT_TRUE(clip_segment(-5.0, 5.0, 15.0, 5.0, 0.0, 0.0, 10.0, 10.0, cx0, cy0, cx1, cy1));
  EXPECT_DOUBLE_EQ(cx0, 0.0);
  EXPECT_DOUBLE_EQ(cy0, 5.0);
  EXPECT_DOUBLE_EQ(cx1, 10.0);
  EXPECT_DOUBLE_EQ(cy1, 5.0);
}

TEST(LineRasterizerTest, ClipSegmentCompletelyOutside)
{
  double cx0 = 0.0, cy0 = 0.0, cx1 = 0.0, cy1 = 0.0;
  EXPECT_FALSE(clip_segment(-10.0, -5.0, -1.0, -5.0, 0.0, 0.0, 10.0, 10.0, cx0, cy0, cx1, cy1));
  EXPECT_FALSE(clip_segment(0.0, 12.0, 10.0, 12.0, 0.0, 0.0, 10.0, 10.0, cx0, cy0, cx1, cy1));
}

TEST(LineRasterizerTest, ClipSegmentNonFiniteReturnsFalse)
{
  double cx0 = 0.0, cy0 = 0.0, cx1 = 0.0, cy1 = 0.0;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(clip_segment(nan, 0.0, 5.0, 5.0, 0.0, 0.0, 10.0, 10.0, cx0, cy0, cx1, cy1));
}

TEST(LineRasterizerTest, BresenhamLineDiagonal)
{
  std::vector<std::pair<int, int>> cells;
  bresenham_line(1, 2, 4, 5, [&cells](int x, int y) {cells.emplace_back(x, y);});
  ASSERT_EQ(cells.size(), 4u);
  EXPECT_EQ(cells[0], std::make_pair(1, 2));
  EXPECT_EQ(cells[1], std::make_pair(2, 3));
  EXPECT_EQ(cells[2], std::make_pair(3, 4));
  EXPECT_EQ(cells[3], std::make_pair(4, 5));
}

TEST(LineRasterizerTest, RasterizeInBoundsOneCell)
{
  // 20x20 grid at 0.1 m/cell, origin (0, 0) -> covers [0, 2) x [0, 2).
  nav2_costmap_2d::Costmap2D grid(20, 20, 0.1, 0.0, 0.0, nav2_costmap_2d::FREE_SPACE);
  // Horizontal line from cell (2, 5) center (0.25, 0.55) to cell (8, 5) center (0.85, 0.55).
  rasterize_segment_to_costmap(
    grid, 0.25, 0.55, 0.85, 0.55,
    0, 0, 20, 20, 0.0, nav2_costmap_2d::LETHAL_OBSTACLE);

  EXPECT_EQ(count_cost(grid, nav2_costmap_2d::LETHAL_OBSTACLE), 7);
  for (unsigned int mx = 2; mx <= 8; ++mx) {
    EXPECT_EQ(grid.getCost(mx, 5), nav2_costmap_2d::LETHAL_OBSTACLE);
  }
  EXPECT_EQ(grid.getCost(1, 5), nav2_costmap_2d::FREE_SPACE);
  EXPECT_EQ(grid.getCost(9, 5), nav2_costmap_2d::FREE_SPACE);
}

TEST(LineRasterizerTest, RasterizePartiallyOutOfBoundsHugeCoordinates)
{
  // 3m x 3m rolling local costmap at 0.025 m resolution (120x120 cells), origin (-1.5, -1.5).
  nav2_costmap_2d::Costmap2D grid(120, 120, 0.025, -1.5, -1.5, nav2_costmap_2d::FREE_SPACE);
  // Door line passing horizontally through y = 0.0125 (cell y=60) from x = -1e6 to x = 1e6.
  rasterize_segment_to_costmap(
    grid, -1e6, 0.0125, 1e6, 0.0125,
    0, 0, 120, 120, 0.0, nav2_costmap_2d::LETHAL_OBSTACLE);

  EXPECT_EQ(count_cost(grid, nav2_costmap_2d::LETHAL_OBSTACLE), 120);
  for (unsigned int mx = 0; mx < 120; ++mx) {
    EXPECT_EQ(grid.getCost(mx, 60), nav2_costmap_2d::LETHAL_OBSTACLE);
  }
}

TEST(LineRasterizerTest, RasterizeCompletelyOutOfBounds)
{
  nav2_costmap_2d::Costmap2D grid(40, 40, 0.05, 0.0, 0.0, nav2_costmap_2d::FREE_SPACE);
  rasterize_segment_to_costmap(
    grid, 50.0, 50.0, 51.0, 50.0,
    0, 0, 40, 40, 0.0, nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_EQ(count_cost(grid, nav2_costmap_2d::LETHAL_OBSTACLE), 0);
}

TEST(LineRasterizerTest, RasterizeRespectsUpdateSubWindow)
{
  nav2_costmap_2d::Costmap2D grid(20, 20, 0.1, 0.0, 0.0, nav2_costmap_2d::FREE_SPACE);
  rasterize_segment_to_costmap(
    grid, 0.05, 0.55, 1.95, 0.55,
    5, 0, 10, 20, 0.0, nav2_costmap_2d::LETHAL_OBSTACLE);

  EXPECT_EQ(count_cost(grid, nav2_costmap_2d::LETHAL_OBSTACLE), 5);
  for (unsigned int mx = 0; mx < 20; ++mx) {
    const unsigned char expected = (mx >= 5 && mx < 10) ?
      nav2_costmap_2d::LETHAL_OBSTACLE : nav2_costmap_2d::FREE_SPACE;
    EXPECT_EQ(grid.getCost(mx, 5), expected);
  }
}

TEST(LineRasterizerTest, RasterizeThickVsOneCell)
{
  nav2_costmap_2d::Costmap2D thin_grid(20, 20, 0.1, 0.0, 0.0, nav2_costmap_2d::FREE_SPACE);
  nav2_costmap_2d::Costmap2D thick_grid(20, 20, 0.1, 0.0, 0.0, nav2_costmap_2d::FREE_SPACE);

  // Horizontal line at y = 1.05 (cell y=10) from x = 0.55 (cell 5) to x = 1.05 (cell 10).
  rasterize_segment_to_costmap(
    thin_grid, 0.55, 1.05, 1.05, 1.05,
    0, 0, 20, 20, 0.0, nav2_costmap_2d::LETHAL_OBSTACLE);
  // thickness_m = 0.2 -> radius = 0.1 m = 1 cell -> paints y in {9, 10, 11} along line + caps.
  rasterize_segment_to_costmap(
    thick_grid, 0.55, 1.05, 1.05, 1.05,
    0, 0, 20, 20, 0.2, nav2_costmap_2d::LETHAL_OBSTACLE);

  const int thin_count = count_cost(thin_grid, nav2_costmap_2d::LETHAL_OBSTACLE);
  const int thick_count = count_cost(thick_grid, nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_EQ(thin_count, 6);
  EXPECT_GT(thick_count, thin_count);
  EXPECT_EQ(thick_grid.getCost(7, 9), nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_EQ(thick_grid.getCost(7, 10), nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_EQ(thick_grid.getCost(7, 11), nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_EQ(thick_grid.getCost(7, 8), nav2_costmap_2d::FREE_SPACE);
  EXPECT_EQ(thick_grid.getCost(7, 12), nav2_costmap_2d::FREE_SPACE);
}
