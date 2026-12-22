#include "../src/arc_preview.hpp"
#include <gtest/gtest.h>

namespace arips_controller
{
TEST(ArcPreview, RemainingArcAndTurn)
{
  std_msgs::msg::Header header;
  header.frame_id = "map";
  ArcPreview view(header, {0, 0, 0});
  Arc arc{42, {.2, .4}, FittedTracker(), .4, .9};
  view.append(arc.velocity, arc.duration(), arc.id, true, false);
  const auto endpoint = predict({}, arc.velocity, .05);
  EXPECT_NEAR(view.pose.x, endpoint.x, 1e-8);
  EXPECT_NEAR(view.pose.y, endpoint.y, 1e-8);
  view.append({0, 1}, .1, 43, false, true);
  const auto & markers = view.output.markers;
  ASSERT_EQ(markers.size(), 8u);
  EXPECT_EQ(markers[3].text, "42");
  EXPECT_EQ(markers[7].text, "~43");
  EXPECT_NEAR(view.pose.x, endpoint.x, 1e-8);
  EXPECT_NEAR(view.pose.yaw, .12, 1e-8);
  EXPECT_NEAR(markers[4].points.back().y, endpoint.y + .18 * std::sin(.12), 1e-8);
  EXPECT_EQ(markers[4].points.back(), markers[5].pose.position);

  size_t slots = 0;
  view.trim(slots);
  EXPECT_EQ(slots, 2u);
  ArcPreview cleared(header, {});
  cleared.trim(slots);
  EXPECT_EQ(slots, 0u);
  ASSERT_EQ(cleared.output.markers.size(), markers.size());
  for (const auto & m : cleared.output.markers) {
    EXPECT_EQ(m.action, visualization_msgs::msg::Marker::DELETE);
  }
}
}  // namespace arips_controller
