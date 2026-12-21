#include <geometry_msgs/msg/twist_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_srvs/srv/set_bool.hpp>

using Command = geometry_msgs::msg::TwistStamped;
using SetBool = std_srvs::srv::SetBool;

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("velocity_gate");
  auto output = node->create_publisher<Command>("cmd_vel", 1);
  auto state = node->create_publisher<std_msgs::msg::Bool>(
    "arips_controller/enabled", rclcpp::QoS(1).transient_local());
  std_msgs::msg::Bool enabled;
  state->publish(enabled);
  auto input = node->create_subscription<Command>(
    "arips_controller/cmd_vel_in", 1, [&](const Command & msg) {
      if (enabled.data) {
        output->publish(msg);
      }
    });
  auto service = node->create_service<SetBool>(
    "arips_controller/set_enabled",
    [&](SetBool::Request::SharedPtr request, SetBool::Response::SharedPtr response) {
      enabled.data = request->data;
      if (!enabled.data) {
        Command stop;
        stop.header.stamp = node->now();
        stop.header.frame_id = "arips_wheel_center";
        output->publish(stop);
      }
      state->publish(enabled);
      response->success = true;
      response->message = enabled.data ? "Enabled" : "Disabled";
      RCLCPP_INFO(node->get_logger(), "Forwarding %s", response->message.c_str());
    });
  rclcpp::spin(node);
  rclcpp::shutdown();
}
