#include <arips_controller_msgs/msg/segment_diagnostics.hpp>
#include <atomic>
#include <QGridLayout>
#include <QLabel>
#include <QTimer>
#include <pluginlib/class_list_macros.hpp>
#include <rviz_common/display_context.hpp>
#include <rviz_common/panel.hpp>
#include <rviz_common/ros_integration/ros_node_abstraction_iface.hpp>
#include "pause_control.hpp"

namespace arips_controller
{
class Panel : public rviz_common::Panel
{
  using SegmentDiagnostics = arips_controller_msgs::msg::SegmentDiagnostics;
  using LatestSegment = std::atomic<SegmentDiagnostics::ConstSharedPtr>;
  std::shared_ptr<LatestSegment> latest_segment_ = std::make_shared<LatestSegment>();
  rclcpp::Subscription<SegmentDiagnostics>::SharedPtr segment_subscription_;
  QTimer refresh_;
  PauseControl * pause_ = new PauseControl();

public:
  Panel()
  {
    auto layout = new QGridLayout(this);
    layout->addWidget(pause_, 0, 0);
    auto segments = new QGridLayout();
    layout->addLayout(segments, 0, 1);
    auto make_field = [](QGridLayout * grid, int row, int column, const char * title) {
        grid->addWidget(new QLabel(title), row, column);
        auto value = new QLabel("—");
        grid->addWidget(value, row, column + 1);
        return value;
      };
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
    });
    refresh_.start(100);
  }

  void onInitialize() override
  {
    auto node = getDisplayContext()->getRosNodeAbstraction().lock()->get_raw_node();
    segment_subscription_ = node->create_subscription<SegmentDiagnostics>(
      "/arips_controller/segment_diagnostics", rclcpp::QoS(1),
      [latest = latest_segment_](SegmentDiagnostics::ConstSharedPtr msg) {
        latest->store(std::move(msg));
      });
    pause_->initialize(node);
  }
};
}  // namespace arips_controller

PLUGINLIB_EXPORT_CLASS(arips_controller::Panel, rviz_common::Panel)
