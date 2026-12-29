#include "arips_navigation_rviz/navigation_panel.hpp"

#include <QLabel>
#include <QPushButton>
#include <QTimer>
#include <QVBoxLayout>

#include <pluginlib/class_list_macros.hpp>
#include <rviz_common/display_context.hpp>
#include <rviz_common/ros_integration/ros_node_abstraction_iface.hpp>

#include "arips_navigation_rviz/navigation_client.hpp"

namespace arips_navigation_rviz
{

NavigationPanel::NavigationPanel(QWidget * parent)
: rviz_common::Panel(parent), status_(new QLabel(this)),
  cancel_button_(new QPushButton("Cancel", this))
{
  auto * layout = new QVBoxLayout(this);
  layout->setContentsMargins(4, 4, 4, 4);
  status_->setWordWrap(true);
  layout->addWidget(status_);
  layout->addWidget(cancel_button_);
  layout->addStretch();

  connect(cancel_button_, &QPushButton::clicked, this, [this]() {
      if (client_) {
        client_->cancel();
        updateStatus();
      }
    });
  auto * timer = new QTimer(this);
  connect(timer, &QTimer::timeout, this, &NavigationPanel::updateStatus);
  timer->start(20);
  updateStatus();
}

void NavigationPanel::onInitialize()
{
  auto node_abstraction = getDisplayContext()->getRosNodeAbstraction().lock();
  if (node_abstraction) {
    client_ = NavigationClient::shared(node_abstraction->get_raw_node());
  }
}

void NavigationPanel::updateStatus()
{
  if (client_) {
    client_->spinSome();
  }
  const bool available = client_ && client_->available();
  QString text = "Idle";
  QString style;
  if (!available) {
    text = "Nav2 not available";
    style = "color: gray";
  } else if (client_->running()) {
    text = "Running";
    style = "color: #008000; font-weight: bold";
  }
  if (client_ && !client_->error().empty()) {
    text += "\n" + QString::fromStdString(client_->error());
    style = "color: #c00000";
  }
  if (status_->text() != text) {
    status_->setText(text);
  }
  if (status_->styleSheet() != style) {
    status_->setStyleSheet(style);
  }
  cancel_button_->setEnabled(available);
}

}  // namespace arips_navigation_rviz

PLUGINLIB_EXPORT_CLASS(arips_navigation_rviz::NavigationPanel, rviz_common::Panel)
