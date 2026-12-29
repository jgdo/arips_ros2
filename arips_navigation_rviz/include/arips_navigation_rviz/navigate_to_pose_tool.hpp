#ifndef ARIPS_NAVIGATION_RVIZ__NAVIGATE_TO_POSE_TOOL_HPP_
#define ARIPS_NAVIGATION_RVIZ__NAVIGATE_TO_POSE_TOOL_HPP_

#include <memory>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <rviz_default_plugins/tools/pose/pose_tool.hpp>

namespace arips_navigation_rviz
{

class NavigationClient;

class NavigateToPoseTool : public rviz_default_plugins::tools::PoseTool
{
  Q_OBJECT

public:
  NavigateToPoseTool();

  void onInitialize() override;

protected:
  void onPoseSet(double x, double y, double theta) override;

  /// ID of the behavior tree for the goals, empty for the default one.
  std::string behavior_tree_;

private:
  rclcpp::Node::SharedPtr node_;
  std::shared_ptr<NavigationClient> client_;
};

/// Same, but docks at the table or other obstacle edge at the pose.
class DockAtPoseTool : public NavigateToPoseTool
{
  Q_OBJECT

public:
  DockAtPoseTool();

  void onInitialize() override;
};

}  // namespace arips_navigation_rviz

#endif  // ARIPS_NAVIGATION_RVIZ__NAVIGATE_TO_POSE_TOOL_HPP_
