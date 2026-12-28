#pragma once

#include <atomic>
#include <optional>
#include <QLabel>
#include <QPushButton>
#include <QTimer>
#include <QSpinBox>
#include <std_msgs/msg/u_int32.hpp>
#include <QVBoxLayout>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_srvs/srv/set_bool.hpp>

namespace arips_controller
{
class PauseControl : public QWidget
{
  using State = std_msgs::msg::Bool;
  using Service = std_srvs::srv::SetBool;
  using Client = rclcpp::Client<Service>;
  using Latest = std::atomic<State::ConstSharedPtr>;
  using Steps = std_msgs::msg::UInt32;

  std::shared_ptr<Latest> latest_ = std::make_shared<Latest>();
  rclcpp::Subscription<State>::SharedPtr subscription_;
  rclcpp::Publisher<Steps>::SharedPtr steps_;
  Client::SharedPtr client_;
  QSpinBox * count_ = new QSpinBox();
  QPushButton * step_ = new QPushButton("Step");
  QPushButton * button_ = new QPushButton("Pause");
  QLabel * status_ = new QLabel("Waiting for controller");
  QTimer timer_;
  std::optional<bool> paused_;
  std::optional<Client::FutureAndRequestId> pending_;
  int ticks_ = 0;

  void forget()
  {
    if (pending_) {client_->remove_pending_request(*pending_);}
    pending_.reset();
  }

  void refresh()
  {
    // The controller publishes after applying each request, including requests from other clients.
    if (auto state = latest_->exchange(nullptr)) {
      paused_ = state->data;
      button_->setText(*paused_ ? "Resume" : "Pause");
      status_->setText(*paused_ ? "Paused" : "Running");
      forget();
    }
    if (pending_ && ++ticks_ >= 40) {
      forget();
      status_->setText("Request timed out");
    }
    if (subscription_->get_publisher_count() == 0) {
      forget();
      paused_.reset();
      status_->setText("Waiting for controller");
    }
    // Only the GeoSegment controller can run single arcs.
    const bool can_step = steps_->get_subscription_count() > 0;
    count_->setVisible(can_step);
    step_->setVisible(can_step);
    step_->setEnabled(paused_.value_or(false) && !pending_);
    button_->setEnabled(paused_.has_value() && !pending_ && client_->service_is_ready());
  }

public:
  PauseControl()
  {
    auto layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->addWidget(button_);
    layout->addWidget(status_);
    count_->setRange(1, 1000);
    count_->setSuffix(" arcs");
    layout->addWidget(count_);
    layout->addWidget(step_);
    count_->hide();
    step_->hide();
    connect(step_, &QPushButton::clicked, this, [this] {
      Steps request;
      request.data = count_->value();
      steps_->publish(request);
    });
    button_->setEnabled(false);
    connect(button_, &QPushButton::clicked, this, [this] {
      auto request = std::make_shared<Service::Request>();
      request->data = !*paused_;
      button_->setEnabled(false);
      status_->setText("Requested");
      ticks_ = 0;
      pending_.emplace(client_->async_send_request(request));
    });
    connect(&timer_, &QTimer::timeout, this, &PauseControl::refresh);
  }

  void initialize(const rclcpp::Node::SharedPtr & node)
  {
    client_ = node->create_client<Service>("/arips_controller/set_paused");
    steps_ = node->create_publisher<Steps>("/arips_controller/step", 1);
    subscription_ = node->create_subscription<State>(
      "/arips_controller/paused", rclcpp::QoS(1).transient_local(),
      [latest = latest_](State::ConstSharedPtr msg) {latest->store(std::move(msg));});
    timer_.start(50);
  }
};
}  // namespace arips_controller
