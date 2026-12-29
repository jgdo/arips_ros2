#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "arips_navigation_rviz/navigation_client.hpp"

using arips_navigation_rviz::NavigationClient;
using NavigateToPose = nav2_msgs::action::NavigateToPose;
using ServerGoal = rclcpp_action::ServerGoalHandle<NavigateToPose>;
using std::chrono::milliseconds;
using Clock = std::chrono::steady_clock;

namespace
{
const char ACTION[] = "/test_navigation_client/navigate_to_pose";

geometry_msgs::msg::PoseStamped pose(double x)
{
  geometry_msgs::msg::PoseStamped result;
  result.header.frame_id = "map";
  result.pose.position.x = x;
  return result;
}
}  // namespace

/// Runs goals until they are canceled. Canceling takes cancel_delay.
class FakeServer
{
public:
  explicit FakeServer(const rclcpp::Node::SharedPtr & node)
  {
    server_ = rclcpp_action::create_server<NavigateToPose>(
      node, ACTION,
      [this](const rclcpp_action::GoalUUID &, NavigateToPose::Goal::ConstSharedPtr) {
        return reject ? rclcpp_action::GoalResponse::REJECT :
        rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
      },
      [](std::shared_ptr<ServerGoal>) {return rclcpp_action::CancelResponse::ACCEPT;},
      [this](std::shared_ptr<ServerGoal> goal) {
        overlap = overlap || goal_ != nullptr;
        goal_ = goal;
        cancel_seen_ = false;
        events.push_back("start " + x(goal));
        behavior_tree = goal->get_goal()->behavior_tree;
      });
    timer_ = node->create_wall_timer(milliseconds(5), [this]() {update();});
  }

  bool driving() const {return goal_ != nullptr;}

  bool reject{false};
  bool overlap{false};
  std::string behavior_tree;
  milliseconds cancel_delay{200};
  std::vector<std::string> events;

private:
  static std::string x(const std::shared_ptr<ServerGoal> & goal)
  {
    return std::to_string(static_cast<int>(goal->get_goal()->pose.pose.position.x));
  }

  void update()
  {
    if (!goal_ || !goal_->is_canceling()) {
      return;
    }
    if (!cancel_seen_) {
      cancel_seen_ = true;
      cancel_time_ = Clock::now();
    }
    if (Clock::now() - cancel_time_ >= cancel_delay) {
      goal_->canceled(std::make_shared<NavigateToPose::Result>());
      events.push_back("canceled " + x(goal_));
      goal_.reset();
    }
  }

  rclcpp_action::Server<NavigateToPose>::SharedPtr server_;
  rclcpp::TimerBase::SharedPtr timer_;
  std::shared_ptr<ServerGoal> goal_;
  bool cancel_seen_{false};
  Clock::time_point cancel_time_;
};

class NavigationClientTest : public testing::Test
{
protected:
  using Events = std::vector<std::string>;

  void SetUp() override
  {
    server_node = std::make_shared<rclcpp::Node>("fake_nav");
    client_node = std::make_shared<rclcpp::Node>("navigation_client");
    server = std::make_unique<FakeServer>(server_node);
    client = std::make_shared<NavigationClient>(client_node, ACTION, milliseconds(1000));
    executor.add_node(server_node);
    // client_node is not added: the client must not depend on who spins the node.
    ASSERT_TRUE(waitFor([this]() {return client->available();}));
  }

  bool waitFor(const std::function<bool()> & condition, milliseconds timeout = milliseconds(5000))
  {
    const auto end = Clock::now() + timeout;
    while (Clock::now() < end) {
      if (condition()) {
        return true;
      }
      client->spinSome();
      executor.spin_once(milliseconds(5));
    }
    return condition();
  }

  void spinFor(milliseconds duration) {waitFor([]() {return false;}, duration);}

  void startGoal(double x)
  {
    client->sendGoal(pose(x));
    ASSERT_TRUE(waitFor([this]() {return server->driving();}));
    spinFor(milliseconds(100));
  }

  rclcpp::executors::SingleThreadedExecutor executor;
  rclcpp::Node::SharedPtr server_node;
  rclcpp::Node::SharedPtr client_node;
  std::unique_ptr<FakeServer> server;
  std::shared_ptr<NavigationClient> client;
};

TEST_F(NavigationClientTest, SendsGoalAndCancels)
{
  EXPECT_FALSE(client->running());
  startGoal(1);
  EXPECT_TRUE(client->running());
  client->cancel();
  EXPECT_TRUE(waitFor([this]() {return !client->running();}));
  EXPECT_EQ(server->events, (Events{"start 1", "canceled 1"}));
  EXPECT_EQ(client->error(), "");
}

TEST_F(NavigationClientTest, NewGoalWaitsForTheEndOfTheOldOne)
{
  startGoal(1);
  client->sendGoal(pose(2));
  EXPECT_TRUE(waitFor([this]() {return server->events.size() == 3;}));
  EXPECT_EQ(server->events, (Events{"start 1", "canceled 1", "start 2"}));
  EXPECT_FALSE(server->overlap);
}

TEST_F(NavigationClientTest, CancelsGoalsOfOtherClients)
{
  auto other = rclcpp_action::create_client<NavigateToPose>(server_node, ACTION);
  ASSERT_TRUE(waitFor([&]() {return other->action_server_is_ready();}));
  NavigateToPose::Goal goal;
  goal.pose = pose(7);
  other->async_send_goal(goal);
  EXPECT_TRUE(waitFor([this]() {return client->running();}));
  client->sendGoal(pose(1));
  EXPECT_TRUE(waitFor([this]() {return server->events.size() == 3;}));
  EXPECT_EQ(server->events, (Events{"start 7", "canceled 7", "start 1"}));
}

TEST_F(NavigationClientTest, LastOfSeveralQuickGoalsWins)
{
  client->sendGoal(pose(1));
  client->sendGoal(pose(2));
  spinFor(milliseconds(3));
  client->sendGoal(pose(3));
  spinFor(milliseconds(1500));
  ASSERT_FALSE(server->events.empty());
  EXPECT_EQ(server->events.back(), "start 3");
  EXPECT_FALSE(server->overlap);
  EXPECT_TRUE(client->running());
}

TEST_F(NavigationClientTest, CancelRightAfterTheGoalStopsIt)
{
  // Stop at every phase of sending
  for (int delay = 0; delay < 30; delay += 2) {
    client->sendGoal(pose(1));
    spinFor(milliseconds(delay));
    client->cancel();
    spinFor(milliseconds(400));
    EXPECT_FALSE(server->driving()) << "after " << delay << " ms";
    EXPECT_FALSE(client->running()) << "after " << delay << " ms";
  }
}

TEST_F(NavigationClientTest, CancelDropsTheWaitingGoal)
{
  startGoal(1);
  client->sendGoal(pose(2));
  spinFor(milliseconds(50));
  client->cancel();
  spinFor(milliseconds(800));
  EXPECT_EQ(server->events, (Events{"start 1", "canceled 1"}));
  EXPECT_FALSE(client->running());
}

TEST_F(NavigationClientTest, DropsTheGoalIfTheOldOneDoesNotStop)
{
  server->cancel_delay = milliseconds(2000);
  startGoal(1);
  client->sendGoal(pose(2));
  EXPECT_TRUE(waitFor([this]() {return !client->error().empty();}));
  EXPECT_TRUE(client->running());
  EXPECT_TRUE(waitFor([this]() {return !server->driving();}));
  spinFor(milliseconds(500));
  EXPECT_EQ(server->events, (Events{"start 1", "canceled 1"}));
  EXPECT_FALSE(client->running());
}

TEST_F(NavigationClientTest, ReportsRejectedGoal)
{
  server->reject = true;
  client->sendGoal(pose(1));
  EXPECT_TRUE(waitFor([this]() {return !client->error().empty();}));
  EXPECT_FALSE(client->running());
}

TEST_F(NavigationClientTest, ForgetsTheGoalIfTheServerDisappears)
{
  startGoal(1);
  executor.remove_node(server_node);
  server.reset();
  server_node.reset();
  EXPECT_TRUE(waitFor([this]() {return !client->available();}));
  EXPECT_FALSE(client->running());
}

int main(int argc, char ** argv)
{
  testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}

TEST_F(NavigationClientTest, SelectsTheBehaviorTree)
{
  client->sendGoal(pose(1), "NavigateAndDock");
  ASSERT_TRUE(waitFor([this]() {return server->driving();}));
  EXPECT_EQ(server->behavior_tree, "NavigateAndDock");
  client->sendGoal(pose(2));
  ASSERT_TRUE(waitFor([this]() {return server->events.back() == "start 2";}));
  EXPECT_EQ(server->behavior_tree, "");
}
