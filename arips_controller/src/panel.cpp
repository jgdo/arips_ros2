#include <arips_controller_msgs/msg/controller_diagnostics.hpp>
#include <arips_controller_msgs/msg/segment_diagnostics.hpp>
#include <atomic>
#include <QGridLayout>
#include <QLabel>
#include <QStackedLayout>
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
  using SegmentDiagnostics = arips_controller_msgs::msg::SegmentDiagnostics;
  using Latest = std::atomic<Diagnostics::ConstSharedPtr>;
  std::shared_ptr<Latest> latest_ = std::make_shared<Latest>();
  rclcpp::Subscription<Diagnostics>::SharedPtr subscription_;
  using LatestSegment = std::atomic<SegmentDiagnostics::ConstSharedPtr>;
  std::shared_ptr<LatestSegment> latest_segment_ = std::make_shared<LatestSegment>();
  rclcpp::Subscription<SegmentDiagnostics>::SharedPtr segment_subscription_;
  QTimer refresh_;
  int idle_ticks_ = 0;
  GateControl * gate_ = new GateControl();

public:
  Panel()
  {
    auto layout = new QGridLayout(this);
    layout->addWidget(gate_, 0, 0);
    auto pages = new QStackedLayout();
    layout->addLayout(pages, 0, 1);
    auto velocity_page = new QWidget();
    auto segment_page = new QWidget();
    pages->addWidget(velocity_page);
    pages->addWidget(segment_page);
    auto make_field = [](QGridLayout * grid, int row, int column, const char * title) {
        grid->addWidget(new QLabel(title), row, column);
        auto value = new QLabel("—");
        grid->addWidget(value, row, column + 1);
        return value;
      };
    auto grid = new QGridLayout(velocity_page);
    auto field = [grid, make_field](int row, int column, const char * title) {
        return make_field(grid, row, column, title);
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

    auto segments = new QGridLayout(segment_page);
    auto state = make_field(segments, 0, 0, "Controller state");
    auto queued = make_field(segments, 1, 0, "Queued arcs");
    auto queue_time = make_field(segments, 2, 0, "Queue remaining");
    auto segment_freshness = make_field(segments, 3, 0, "Diagnostics");
    auto arc = make_field(segments, 0, 2, "Executing arc");
    auto progress = make_field(segments, 1, 2, "Arc progress");
    auto arc_linear = make_field(segments, 2, 2, "Linear");
    auto arc_angular = make_field(segments, 3, 2, "Angular");
    auto segment_interval = make_field(segments, 0, 4, "Cycle interval");
    auto segment_total = make_field(segments, 1, 4, "Controller");
    auto preview = make_field(segments, 2, 4, "Preview");
    auto scan_age = make_field(segments, 3, 4, "Scan age");
    auto static_layer = make_field(segments, 4, 0, "Static layer");
    auto obstacle_layer = make_field(segments, 4, 2, "Obstacle layer");
    auto inflation_layer = make_field(segments, 4, 4, "Inflation layer");
    auto refresh_count = make_field(segments, 5, 0, "Forced refreshes");
    auto update_time = make_field(segments, 5, 2, "Last refresh");
    segments->addWidget(new QLabel("Last brake"), 6, 0);
    auto brake = new QLabel("—");
    brake->setTextFormat(Qt::PlainText);
    brake->setWordWrap(true);
    segments->addWidget(brake, 6, 1, 1, 5);
    segment_freshness->setText("Waiting");

    // Only the GUI thread touches widgets. Keep the last cycle visible after a stop.
    connect(&refresh_, &QTimer::timeout, this, [=, this, segment_idle_ticks = 0]() mutable {
      auto ms = [](double value) {return QString::number(value, 'f', 3) + " ms";};
      const auto segment = latest_segment_->exchange(nullptr);
      const bool segment_mode = segment_subscription_ &&
        (segment_subscription_->get_publisher_count() ||
        (pages->currentWidget() == segment_page &&
        (!subscription_ || !subscription_->get_publisher_count())));
      pages->setCurrentWidget(segment_mode ? segment_page : velocity_page);
      if (segment) {
        segment_idle_ticks = 10;
        segment_freshness->setText("Live");
        state->setText(QString::fromStdString(segment->state));
        queued->setNum(static_cast<int>(segment->queued_arcs));
        queue_time->setText(QString::number(segment->queue_remaining, 'f', 3) + " s");
        segment_interval->setText(
          segment->cycle_interval_ms > 0 ? ms(segment->cycle_interval_ms) : "—");
        segment_total->setText(ms(segment->controller_duration_ms));
        preview->setText(ms(segment->preview_duration_ms));
        scan_age->setText(segment->last_scan_age == -1. ? "—" :
          QString::number(segment->last_scan_age, 'f', 3) + " s");
        auto layer_status = [](bool current) {return current ? "Current" : "Not current";};
        static_layer->setText(layer_status(segment->static_layer_current));
        obstacle_layer->setText(layer_status(segment->obstacle_layer_current));
        inflation_layer->setText(layer_status(segment->inflation_layer_current));
        refresh_count->setText(QString::number(segment->costmap_refresh_count));
        update_time->setText(segment->costmap_refresh_count ?
          ms(segment->costmap_update_duration_ms) : "—");
        brake->setText(segment->brake_reason.empty() ? "—" :
          QString::fromStdString(segment->brake_reason));
        const bool executing = segment->executing_id >= 0;
        arc->setText(executing ? QString::number(segment->executing_id) : "—");
        progress->setText(executing ?
          QString::number(100 * segment->completion_fraction, 'f', 1) + "%" : "—");
        arc_linear->setText(executing ?
          QString::number(segment->linear_velocity, 'f', 3) + " m/s" : "—");
        arc_angular->setText(executing ?
          QString::number(segment->angular_velocity, 'f', 3) + " rad/s" : "—");
      } else if (segment_idle_ticks > 0 && --segment_idle_ticks == 0) {
        segment_freshness->setText("Stale");
      }

      const auto msg = latest_->exchange(nullptr);
      if (!msg) {
        if (idle_ticks_ > 0 && --idle_ticks_ == 0) {
          freshness->setText("Stale");
        }
        return;
      }
      idle_ticks_ = 10;
      freshness->setText("Live");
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
    segment_subscription_ = node->create_subscription<SegmentDiagnostics>(
      "/arips_controller/segment_diagnostics", rclcpp::QoS(1),
      [latest = latest_segment_](SegmentDiagnostics::ConstSharedPtr msg) {
        latest->store(std::move(msg));
      });
    gate_->initialize(node);
  }
};
}  // namespace arips_controller

PLUGINLIB_EXPORT_CLASS(arips_controller::Panel, rviz_common::Panel)
