#pragma once

#include <atomic>
#include <optional>
#include <QLabel>
#include <QPushButton>
#include <QTimer>
#include <QVBoxLayout>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_srvs/srv/set_bool.hpp>

namespace arips_controller
{
class GateControl : public QWidget
{
  using State = std_msgs::msg::Bool;
  using Service = std_srvs::srv::SetBool;
  using Client = rclcpp::Client<Service>;
  using Latest = std::atomic<State::ConstSharedPtr>;

  std::shared_ptr<Latest> latest_ = std::make_shared<Latest>();
  rclcpp::Subscription<State>::SharedPtr subscription_;
  Client::SharedPtr client_;
  QPushButton * button_ = new QPushButton("Enable velocity");
  QLabel * status_ = new QLabel("Waiting for gate");
  QTimer timer_;
  std::optional<bool> enabled_;
  std::optional<Client::FutureAndRequestId> pending_;
  int ticks_ = 0;

  void refresh()
  {
    // The gate publishes after applying each request, including requests from other clients.
    if (auto state = latest_->exchange(nullptr)) {
      enabled_ = state->data;
      button_->setText(*enabled_ ? "Disable velocity" : "Enable velocity");
      status_->setText(*enabled_ ? "Enabled" : "Disabled");
      if (pending_) {
        client_->remove_pending_request(*pending_);
        pending_.reset();
      }
    }
    if (pending_ && ++ticks_ >= 40) {
      client_->remove_pending_request(*pending_);
      pending_.reset();
      status_->setText("Gate response timed out");
    }
    if (subscription_->get_publisher_count() == 0) {
      enabled_.reset();
      status_->setText("Waiting for gate");
    }
    button_->setEnabled(enabled_.has_value() && !pending_ && client_->service_is_ready());
  }

public:
  GateControl()
  {
    auto layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->addWidget(button_);
    layout->addWidget(status_);
    button_->setEnabled(false);
    connect(button_, &QPushButton::clicked, this, [this] {
      auto request = std::make_shared<Service::Request>();
      request->data = !*enabled_;
      button_->setEnabled(false);
      status_->setText("Waiting for gate");
      ticks_ = 0;
      pending_.emplace(client_->async_send_request(request));
    });
    connect(&timer_, &QTimer::timeout, this, &GateControl::refresh);
  }

  void initialize(const rclcpp::Node::SharedPtr & node)
  {
    client_ = node->create_client<Service>("/arips_controller/set_enabled");
    subscription_ = node->create_subscription<State>(
      "/arips_controller/enabled", rclcpp::QoS(1).transient_local(),
      [latest = latest_](State::ConstSharedPtr msg) {latest->store(std::move(msg));});
    timer_.start(50);
  }
};
}  // namespace arips_controller
