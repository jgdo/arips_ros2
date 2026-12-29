#ifndef ARIPS_NAVIGATION_RVIZ__NAVIGATION_CLIENT_HPP_
#define ARIPS_NAVIGATION_RVIZ__NAVIGATION_CLIENT_HPP_

#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>

#include <action_msgs/msg/goal_status_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav2_msgs/action/navigate_to_pose.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

namespace arips_navigation_rviz
{

/// Starts and cancels NavigateToPose goals.
/**
 * A new goal is sent only after all older ones, also those of other clients, have ended. Nav2
 * ignores a cancel request or drops the new goal if the new goal arrives during the canceling.
 *
 * It has its own executor. RViz spins its node only 10 ms per frame, and while driving the topics
 * of the displays can delay the answers of the action server there by many seconds.
 *
 * Not thread safe: call everything from one thread. In RViz that is the GUI thread.
 */
class NavigationClient : public std::enable_shared_from_this<NavigationClient>
{
public:
  using NavigateToPose = nav2_msgs::action::NavigateToPose;

  /// Return the instance that the panel and the tool share.
  static std::shared_ptr<NavigationClient> shared(const rclcpp::Node::SharedPtr & node);

  explicit NavigationClient(
    const rclcpp::Node::SharedPtr & node,
    const std::string & action_name = "/navigate_to_pose",
    std::chrono::milliseconds timeout = std::chrono::seconds(10));

  /// Handle the received answers and messages. Call it regularly.
  void spinSome();

  /// Cancel everything, then drive to the pose. An empty behavior tree is the default one.
  void sendGoal(
    const geometry_msgs::msg::PoseStamped & pose, const std::string & behavior_tree = "");

  /// Cancel all goals and drop the one that waits to be sent.
  void cancel();

  bool available() const {return available_;}

  /// True from the call of sendGoal() until no goal is active.
  bool running() const;

  /// The last problem, empty if there is none.
  const std::string & error() const {return error_;}

private:
  using Clock = std::chrono::steady_clock;
  using GoalHandle = rclcpp_action::ClientGoalHandle<NavigateToPose>;

  void advance();
  void requestCancel();
  void requestGoal();
  void onStatus(const action_msgs::msg::GoalStatusArray & message);
  void onTimer();
  void reset();
  void setError(const std::string & text);

  rclcpp::Node::SharedPtr node_;
  std::chrono::milliseconds timeout_;
  rclcpp::CallbackGroup::SharedPtr callback_group_;
  rclcpp_action::Client<NavigateToPose>::SharedPtr client_;
  rclcpp::Subscription<action_msgs::msg::GoalStatusArray>::SharedPtr status_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::executors::SingleThreadedExecutor executor_;

  bool available_{false};
  std::string error_;

  std::optional<NavigateToPose::Goal> waiting_goal_;
  Clock::time_point waiting_deadline_;
  bool cancel_wanted_{false};

  // Number of the unanswered request, 0 if there is none. Late answers have another number.
  uint64_t last_request_{0};
  uint64_t cancel_request_{0};
  uint64_t goal_request_{0};
  Clock::time_point request_deadline_;

  std::map<rclcpp_action::GoalUUID, int8_t> status_;
  std::set<rclcpp_action::GoalUUID> active_;
  // Goals the server agreed to cancel but did not report as ended yet
  std::set<rclcpp_action::GoalUUID> canceling_;
};

}  // namespace arips_navigation_rviz

#endif  // ARIPS_NAVIGATION_RVIZ__NAVIGATION_CLIENT_HPP_
