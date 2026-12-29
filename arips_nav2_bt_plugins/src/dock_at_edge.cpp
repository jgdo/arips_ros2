#include <string>

#include "arips_action_msgs/action/dock_at_edge.hpp"
#include "behaviortree_cpp/bt_factory.h"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav2_behavior_tree/bt_action_node.hpp"

namespace arips_nav2_bt_plugins
{

// Drives straight against an obstacle edge, or back from it (undock).
class DockAtEdge
  : public nav2_behavior_tree::BtActionNode<arips_action_msgs::action::DockAtEdge>
{
public:
  DockAtEdge(const std::string & xml_tag_name, const BT::NodeConfiguration & conf)
  : BtActionNode(xml_tag_name, "/dock_at_edge", conf)
  {
  }

  static BT::PortsList providedPorts()
  {
    return providedBasicPorts({
      BT::InputPort<geometry_msgs::msg::PoseStamped>("goal", "Wanted pose at the edge"),
      BT::InputPort<double>("gap", 0.0, "Distance to keep to the edge [m]"),
      BT::InputPort<bool>("undock", false, "Drive back instead, if the robot is docked"),
      BT::OutputPort<double>("final_gap", "Remaining distance to the edge [m]"),
      BT::OutputPort<uint16_t>("error_code_id", "Error code"),
      BT::OutputPort<std::string>("error_msg", "Error message")
    });
  }

  void on_tick() override
  {
    getInput("gap", goal_.gap);
    getInput("undock", goal_.undock);
    if (!goal_.undock && !getInput("goal", goal_.pose)) {
      setOutput("error_msg", "Missing goal input");
      should_send_goal_ = false;
    }
  }

  BT::NodeStatus on_success() override {return report(BT::NodeStatus::SUCCESS);}
  BT::NodeStatus on_aborted() override {return report(BT::NodeStatus::FAILURE);}

private:
  BT::NodeStatus report(BT::NodeStatus status)
  {
    if (result_.result) {
      setOutput("final_gap", result_.result->final_gap);
      setOutput("error_code_id", result_.result->error_code);
      setOutput("error_msg", result_.result->error_msg);
    }
    return status;
  }
};

}  // namespace arips_nav2_bt_plugins

BT_REGISTER_NODES(factory)
{
  factory.registerNodeType<arips_nav2_bt_plugins::DockAtEdge>("DockAtEdge");
}
