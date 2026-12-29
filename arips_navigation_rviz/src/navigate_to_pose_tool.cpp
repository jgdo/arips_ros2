#include "arips_navigation_rviz/navigate_to_pose_tool.hpp"

#include <QTimer>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <rviz_common/display_context.hpp>
#include <rviz_common/load_resource.hpp>
#include <rviz_common/ros_integration/ros_node_abstraction_iface.hpp>

#include "arips_navigation_rviz/navigation_client.hpp"

namespace arips_navigation_rviz
{

NavigateToPoseTool::NavigateToPoseTool()
{
  shortcut_key_ = 'v';
}

void NavigateToPoseTool::onInitialize()
{
  PoseTool::onInitialize();
  setName("Navigate to pose");
  setDescription("Cancel the running navigation and drive to a pose");
  setIcon(rviz_common::loadPixmap("package://rviz_default_plugins/icons/classes/SetGoal.png"));
  auto node_abstraction = context_->getRosNodeAbstraction().lock();
  if (node_abstraction) {
    node_ = node_abstraction->get_raw_node();
    client_ = NavigationClient::shared(node_);
    // The tool must also work without the panel.
    auto * timer = new QTimer(this);
    connect(timer, &QTimer::timeout, this, [this]() {client_->spinSome();});
    timer->start(20);
  }
}

void NavigateToPoseTool::onPoseSet(double x, double y, double theta)
{
  if (!client_) {
    return;
  }
  geometry_msgs::msg::PoseStamped goal;
  goal.header.stamp = node_->get_clock()->now();
  goal.header.frame_id = context_->getFixedFrame().toStdString();
  goal.pose.position.x = x;
  goal.pose.position.y = y;
  goal.pose.orientation = orientationAroundZAxis(theta);
  logPose("goal", goal.pose.position, goal.pose.orientation, theta, goal.header.frame_id);
  client_->sendGoal(goal, behavior_tree_);
}

DockAtPoseTool::DockAtPoseTool()
{
  shortcut_key_ = 'b';
  behavior_tree_ = "NavigateAndDock";
}

void DockAtPoseTool::onInitialize()
{
  NavigateToPoseTool::onInitialize();
  setName("Dock at pose");
  setDescription("Cancel the running navigation and dock at the obstacle edge at a pose");
}

}  // namespace arips_navigation_rviz

PLUGINLIB_EXPORT_CLASS(arips_navigation_rviz::NavigateToPoseTool, rviz_common::Tool)
PLUGINLIB_EXPORT_CLASS(arips_navigation_rviz::DockAtPoseTool, rviz_common::Tool)
