#ifndef ARIPS_NAVIGATION_RVIZ__NAVIGATE_TO_POSE_TOOL_HPP_
#define ARIPS_NAVIGATION_RVIZ__NAVIGATE_TO_POSE_TOOL_HPP_

#include <memory>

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

private:
  rclcpp::Node::SharedPtr node_;
  std::shared_ptr<NavigationClient> client_;
};

}  // namespace arips_navigation_rviz

#endif  // ARIPS_NAVIGATION_RVIZ__NAVIGATE_TO_POSE_TOOL_HPP_
