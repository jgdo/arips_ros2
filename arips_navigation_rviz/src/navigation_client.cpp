#include "arips_navigation_rviz/navigation_client.hpp"

#include <memory>
#include <string>

#include <action_msgs/msg/goal_status.hpp>

namespace arips_navigation_rviz
{

namespace
{
bool isActive(int8_t status)
{
  using action_msgs::msg::GoalStatus;
  return status == GoalStatus::STATUS_ACCEPTED || status == GoalStatus::STATUS_EXECUTING ||
         status == GoalStatus::STATUS_CANCELING;
}
}  // namespace

std::shared_ptr<NavigationClient> NavigationClient::shared(const rclcpp::Node::SharedPtr & node)
{
  static std::weak_ptr<NavigationClient> instance;
  auto client = instance.lock();
  if (!client) {
    client = std::make_shared<NavigationClient>(node);
    instance = client;
  }
  return client;
}

NavigationClient::NavigationClient(
  const rclcpp::Node::SharedPtr & node, const std::string & action_name,
  std::chrono::milliseconds timeout)
: node_(node), timeout_(timeout)
{
  callback_group_ = node_->create_callback_group(
    rclcpp::CallbackGroupType::MutuallyExclusive, false);
  executor_.add_callback_group(callback_group_, node_->get_node_base_interface());

  client_ = rclcpp_action::create_client<NavigateToPose>(node_, action_name, callback_group_);
  rclcpp::SubscriptionOptions options;
  options.callback_group = callback_group_;
  // The status topic also reports the goals of other clients.
  status_sub_ = node_->create_subscription<action_msgs::msg::GoalStatusArray>(
    action_name + "/_action/status", rclcpp::QoS(1).reliable().transient_local(),
    [this](const action_msgs::msg::GoalStatusArray & message) {onStatus(message);}, options);
  timer_ = node_->create_wall_timer(
    std::chrono::milliseconds(250), [this]() {onTimer();}, callback_group_);
}

void NavigationClient::spinSome()
{
  executor_.spin_some(std::chrono::milliseconds(10));
}

bool NavigationClient::running() const
{
  return waiting_goal_ || goal_request_ != 0 || !active_.empty() || !canceling_.empty();
}

void NavigationClient::sendGoal(
  const geometry_msgs::msg::PoseStamped & pose, const std::string & behavior_tree)
{
  error_.clear();
  if (!client_->action_server_is_ready()) {
    setError("Goal not sent: Nav2 is not available");
    return;
  }
  waiting_goal_.emplace();
  waiting_goal_->pose = pose;
  waiting_goal_->behavior_tree = behavior_tree;
  waiting_deadline_ = Clock::now() + timeout_;
  cancel_wanted_ = true;
  advance();
}

void NavigationClient::cancel()
{
  error_.clear();
  waiting_goal_.reset();
  if (!client_->action_server_is_ready()) {
    setError("Not canceled: Nav2 is not available");
    return;
  }
  cancel_wanted_ = true;
  advance();
}

void NavigationClient::advance()
{
  // One request at a time: a cancel request could overtake a goal request and miss that goal.
  if (goal_request_ != 0 || cancel_request_ != 0) {
    return;
  }
  if (cancel_wanted_) {
    requestCancel();
  } else if (waiting_goal_ && active_.empty() && canceling_.empty()) {
    requestGoal();
  }
}

void NavigationClient::requestCancel()
{
  cancel_wanted_ = false;
  cancel_request_ = ++last_request_;
  request_deadline_ = Clock::now() + timeout_;
  client_->async_cancel_all_goals(
    [weak = weak_from_this(), request = cancel_request_](
      rclcpp_action::Client<NavigateToPose>::CancelResponse::SharedPtr response) {
      auto self = weak.lock();
      if (!self || self->cancel_request_ != request) {
        return;
      }
      self->cancel_request_ = 0;
      for (const auto & goal : response->goals_canceling) {
        const auto status = self->status_.find(goal.goal_id.uuid);
        if (status == self->status_.end() || isActive(status->second)) {
          self->canceling_.insert(goal.goal_id.uuid);
        }
      }
      self->advance();
    });
}

void NavigationClient::requestGoal()
{
  const NavigateToPose::Goal goal = *waiting_goal_;
  waiting_goal_.reset();
  goal_request_ = ++last_request_;
  request_deadline_ = Clock::now() + timeout_;

  rclcpp_action::Client<NavigateToPose>::SendGoalOptions options;
  options.goal_response_callback =
    [weak = weak_from_this(), request = goal_request_](GoalHandle::SharedPtr handle) {
      auto self = weak.lock();
      if (!self) {
        return;
      }
      if (self->goal_request_ != request) {
        // Reported as failed already, so it must not drive now.
        if (handle) {
          self->client_->async_cancel_goal(handle);
        }
        return;
      }
      self->goal_request_ = 0;
      if (!handle) {
        self->setError("Nav2 rejected the goal");
      } else if (self->status_.count(handle->get_goal_id()) == 0) {
        self->active_.insert(handle->get_goal_id());
      }
      self->advance();
    };
  client_->async_send_goal(goal, options);
}

void NavigationClient::onStatus(const action_msgs::msg::GoalStatusArray & message)
{
  status_.clear();
  active_.clear();
  for (const auto & goal : message.status_list) {
    const auto & id = goal.goal_info.goal_id.uuid;
    status_[id] = goal.status;
    if (isActive(goal.status)) {
      active_.insert(id);
    } else {
      canceling_.erase(id);
    }
  }
  advance();
}

void NavigationClient::onTimer()
{
  available_ = client_->action_server_is_ready();
  if (!available_) {
    if (waiting_goal_ || goal_request_ != 0) {
      setError("Goal dropped: Nav2 is not available anymore");
    }
    reset();
    return;
  }

  const auto now = Clock::now();
  if ((goal_request_ != 0 || cancel_request_ != 0) && now > request_deadline_) {
    setError(
      goal_request_ != 0 ? "Nav2 did not answer the goal" : "Nav2 did not answer the cancel request");
    goal_request_ = 0;
    cancel_request_ = 0;
    // Without an answer it is unknown what runs, so do not send another goal on top.
    waiting_goal_.reset();
  }
  if (waiting_goal_ && now > waiting_deadline_) {
    waiting_goal_.reset();
    setError("Goal not sent: the previous one did not stop");
  }
  if (!waiting_goal_ && active_.empty() && now > waiting_deadline_) {
    // The server forgets ended goals. Do not wait forever for one whose end was missed.
    canceling_.clear();
  }
  advance();
}

void NavigationClient::reset()
{
  waiting_goal_.reset();
  cancel_wanted_ = false;
  goal_request_ = 0;
  cancel_request_ = 0;
  status_.clear();
  active_.clear();
  canceling_.clear();
}

void NavigationClient::setError(const std::string & text)
{
  error_ = text;
  RCLCPP_ERROR(node_->get_logger(), "Navigation: %s", text.c_str());
}

}  // namespace arips_navigation_rviz
