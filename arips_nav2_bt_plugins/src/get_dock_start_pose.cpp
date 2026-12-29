#include <memory>
#include <string>

#include "arips_action_msgs/srv/get_dock_start_pose.hpp"
#include "behaviortree_cpp/bt_factory.h"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav2_behavior_tree/bt_service_node.hpp"

namespace arips_nav2_bt_plugins
{

// Looks for an obstacle edge at the goal and returns where DockAtEdge should start. SUCCESS
// also without an edge, see edge_found. FAILURE if the edge is too oblique.
class GetDockStartPose
  : public nav2_behavior_tree::BtServiceNode<arips_action_msgs::srv::GetDockStartPose>
{
public:
  using Service = arips_action_msgs::srv::GetDockStartPose;

  GetDockStartPose(const std::string & xml_tag_name, const BT::NodeConfiguration & conf)
  : BtServiceNode(xml_tag_name, conf, "/get_dock_start_pose")
  {
  }

  static BT::PortsList providedPorts()
  {
    return providedBasicPorts({
      BT::InputPort<geometry_msgs::msg::PoseStamped>("goal", "Wanted pose at the edge"),
      BT::OutputPort<geometry_msgs::msg::PoseStamped>("start_pose", "Where docking starts"),
      BT::OutputPort<bool>("edge_found", "True if there is an edge close to the goal"),
      BT::OutputPort<bool>("at_start", "True if the robot is at start_pose already"),
      BT::OutputPort<std::string>("error_msg", "Error message")
    });
  }

  void on_tick() override
  {
    setOutput("edge_found", false);
    setOutput("at_start", false);
    if (!getInput("goal", request_->goal)) {
      setOutput("error_msg", "Missing goal input");
      should_send_request_ = false;
    }
  }

  BT::NodeStatus on_completion(std::shared_ptr<Service::Response> response) override
  {
    setOutput("error_msg", response->error_message);
    if (!response->success) {
      return BT::NodeStatus::FAILURE;
    }
    setOutput("start_pose", response->start_pose);
    setOutput("edge_found", response->edge_found);
    setOutput("at_start", response->at_start);
    return BT::NodeStatus::SUCCESS;
  }
};

}  // namespace arips_nav2_bt_plugins

BT_REGISTER_NODES(factory)
{
  factory.registerNodeType<arips_nav2_bt_plugins::GetDockStartPose>("GetDockStartPose");
}
