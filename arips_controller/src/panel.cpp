#include <arips_controller_msgs/msg/controller_diagnostics.hpp>
#include <atomic>
#include <QGridLayout>
#include <QLabel>
#include <QTimer>
#include <pluginlib/class_list_macros.hpp>
#include <rviz_common/display_context.hpp>
#include <rviz_common/panel.hpp>
#include <rviz_common/ros_integration/ros_node_abstraction_iface.hpp>
#include "gate_control.hpp"

namespace arips_controller
{
class Panel : public rviz_common::Panel
{
  using Diagnostics = arips_controller_msgs::msg::ControllerDiagnostics;
  using Latest = std::atomic<Diagnostics::ConstSharedPtr>;
  std::shared_ptr<Latest> latest_ = std::make_shared<Latest>();
  rclcpp::Subscription<Diagnostics>::SharedPtr subscription_;
  QTimer refresh_;
  int idle_ticks_ = 0;
  GateControl * gate_ = new GateControl();

public:
  Panel()
  {
    auto grid = new QGridLayout(this);
    grid->addWidget(gate_, 0, 0, 4, 1);
    auto field = [grid](int row, int column, const char * title) {
        grid->addWidget(new QLabel(title), row, column);
        auto value = new QLabel("—");
        grid->addWidget(value, row, column + 1);
        return value;
      };
    auto cycle = field(0, 1, "Command");
    auto limiter = field(1, 1, "Speed limit");
    auto proximity = field(2, 1, "Near obstacle");
    auto close = field(3, 1, "Close lookahead");
    auto lookahead = field(0, 3, "Lookahead");
    auto target = field(1, 3, "Target distance");
    auto retries = field(2, 3, "Collision retries");
    auto samples = field(3, 3, "Simulated poses");
    auto linear = field(0, 5, "Linear");
    auto angular = field(1, 5, "Angular");
    auto acceleration = field(2, 5, "Centrifugal");
    auto remaining = field(4, 3, "Segment left");
    auto stopping = field(3, 5, "Stop distance");
    auto freshness = field(4, 1, "Diagnostics");
    auto interval = field(5, 1, "Cycle interval");
    auto total = field(6, 1, "Controller");
    auto tf = field(5, 3, "TF");
    auto wait = field(6, 3, "Costmap wait");
    auto simulation = field(5, 5, "Simulation");
    auto publish = field(6, 5, "Publishing");
    freshness->setText("Waiting");
    // Only the GUI thread touches widgets. Keep the last cycle visible after a stop.
    connect(&refresh_, &QTimer::timeout, this, [=, this] {
      const auto msg = latest_->exchange(nullptr);
      if (!msg) {
        if (idle_ticks_ > 0 && --idle_ticks_ == 0) {
          freshness->setText("Stale");
        }
        return;
      }
      idle_ticks_ = 10;
      freshness->setText("Live");
      auto ms = [](double value) {return QString::number(value, 'f', 3) + " ms";};
      interval->setText(msg->cycle_interval_ms > 0 ? ms(msg->cycle_interval_ms) : "—");
      total->setText(ms(msg->controller_duration_ms));
      tf->setText(ms(msg->tf_duration_ms));
      wait->setText(ms(msg->costmap_lock_wait_ms));
      simulation->setText(ms(msg->simulation_duration_ms));
      publish->setText(ms(msg->publish_duration_ms));
      cycle->setText(msg->command_valid ? "Valid" : "Blocked");
      limiter->setText(QString::fromStdString(msg->linear_velocity_limiter));
      proximity->setText(msg->collision_proximity ? "Yes" : "No");
      close->setText(msg->close_lookahead_active ? "Active" : "Inactive");
      lookahead->setText(QString::number(msg->lookahead_distance, 'f', 3) + " m");
      target->setText(QString::number(msg->target_distance, 'f', 3) + " m");
      remaining->setText(QString::number(msg->segment_remaining, 'f', 3) + " m");
      stopping->setText(QString::number(msg->stopping_distance, 'f', 3) + " m");
      retries->setNum(static_cast<int>(msg->collision_retries));
      samples->setNum(static_cast<int>(msg->simulation_samples));
      linear->setText(QString::number(msg->linear_velocity, 'f', 3) + " m/s");
      angular->setText(QString::number(msg->angular_velocity, 'f', 3) + " rad/s");
      acceleration->setText(QString::number(msg->centrifugal_acceleration, 'f', 4) + " m/s²");
    });
    refresh_.start(100);
  }

  void onInitialize() override
  {
    auto node = getDisplayContext()->getRosNodeAbstraction().lock()->get_raw_node();
    subscription_ = node->create_subscription<Diagnostics>(
      "/arips_controller/diagnostics", rclcpp::QoS(1),
      [latest = latest_](Diagnostics::ConstSharedPtr msg) {latest->store(std::move(msg));});
    gate_->initialize(node);
  }
};
}  // namespace arips_controller

PLUGINLIB_EXPORT_CLASS(arips_controller::Panel, rviz_common::Panel)
