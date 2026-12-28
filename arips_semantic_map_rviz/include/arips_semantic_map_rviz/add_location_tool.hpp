#ifndef ARIPS_SEMANTIC_MAP_RVIZ__ADD_LOCATION_TOOL_HPP_
#define ARIPS_SEMANTIC_MAP_RVIZ__ADD_LOCATION_TOOL_HPP_

#include <QObject>

#include <arips_semantic_map_msgs/srv/add_location.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rviz_default_plugins/tools/pose/pose_tool.hpp>

namespace arips_semantic_map_rviz
{

/// Click and drag on the map to set a pose, then enter the names of the location.
class AddLocationTool : public rviz_default_plugins::tools::PoseTool
{
  Q_OBJECT

public:
  AddLocationTool();

  void onInitialize() override;

protected:
  void onPoseSet(double x, double y, double theta) override;

private:
  void askNamesAndSubmit(double x, double y, double theta);

  rclcpp::Node::SharedPtr node_;
  rclcpp::Client<arips_semantic_map_msgs::srv::AddLocation>::SharedPtr client_;
};

}  // namespace arips_semantic_map_rviz

#endif  // ARIPS_SEMANTIC_MAP_RVIZ__ADD_LOCATION_TOOL_HPP_
