#include <gtest/gtest.h>
#include "../src/indicator.hpp"

namespace arips_controller
{
TEST(Indicator, OneMetreInCommandedDirection)
{
  for (double v : {-0.1, 0.1}) {
    for (double w : {-2.0, -0.02, 0.02, 2.0}) {
      auto array = wheelIndicators(std_msgs::msg::Header{}, {v, w}, 0.4, 0.5);
      ASSERT_EQ(array.markers.size(), 3u);
      const auto & center = array.markers[2];
      EXPECT_EQ(center.action, Marker::ADD);
      EXPECT_LT(center.scale.x, array.markers[0].scale.x);
      EXPECT_EQ(center.color.r, 1);
      ASSERT_GT(center.points.size(), 2u);
      EXPECT_EQ(center.points.front().x, 0);
      EXPECT_EQ(center.points.front().y, 0);
      EXPECT_GT(center.points[1].x * v, 0);
      double length = 0;
      for (size_t i = 1; i < center.points.size(); ++i) {
        const auto & a = center.points[i - 1];
        const auto & b = center.points[i];
        length += std::hypot(b.x - a.x, b.y - a.y);
        EXPECT_NEAR(std::hypot(b.x, b.y - v / w), std::abs(v / w), 1e-10);
      }
      EXPECT_NEAR(length, 1.0, 0.0004);
    }
  }
}

TEST(Indicator, RemovesOutOfRangeArcs)
{
  for (Velocity cmd : {Velocity{}, Velocity{0, 1}, Velocity{0.1, 0},
    Velocity{0.1, 2.01}, Velocity{0.1, 0.019}})
  {
    auto array = wheelIndicators(std_msgs::msg::Header{}, cmd, 0.4, 0.5);
    EXPECT_EQ(array.markers.at(2).action, Marker::DELETE);
  }
  auto straight = wheelIndicators(std_msgs::msg::Header{}, {0.1, 0}, 0.4, 0.5);
  EXPECT_DOUBLE_EQ(straight.markers[0].points.back().x, 0.05);
  EXPECT_DOUBLE_EQ(straight.markers[1].points.back().y, 0.2);
}
}  // namespace arips_controller
