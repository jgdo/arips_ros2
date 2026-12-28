#include "arips_semantic_map_rviz/add_location_tool.hpp"

#include <memory>
#include <string>

#include <QInputDialog>
#include <QMessageBox>
#include <QStringList>
#include <QTimer>

#include <pluginlib/class_list_macros.hpp>
#include <rviz_common/display_context.hpp>
#include <rviz_common/ros_integration/ros_node_abstraction_iface.hpp>

namespace arips_semantic_map_rviz
{

AddLocationTool::AddLocationTool()
{
  shortcut_key_ = 'l';
  setName("Add location");
  setDescription("Add a named location to the semantic map");
}

void AddLocationTool::onInitialize()
{
  PoseTool::onInitialize();
  setName("Add location");
  auto node_abstraction = context_->getRosNodeAbstraction().lock();
  if (node_abstraction) {
    node_ = node_abstraction->get_raw_node();
    client_ = node_->create_client<arips_semantic_map_msgs::srv::AddLocation>(
      "/semantic_map_server/add_location");
  }
}

void AddLocationTool::onPoseSet(double x, double y, double theta)
{
  // Ask after the mouse event is finished: a dialog would block its processing.
  QTimer::singleShot(0, this, [this, x, y, theta]() {askNamesAndSubmit(x, y, theta);});
}

void AddLocationTool::askNamesAndSubmit(double x, double y, double theta)
{
  const QString title = "Add location";
  if (context_->getFixedFrame() != QStringLiteral("map")) {
    QMessageBox::warning(nullptr, title, "Set the fixed frame of RViz to 'map' first.");
    return;
  }
  if (!client_ || !client_->service_is_ready()) {
    QMessageBox::warning(nullptr, title, "The semantic map server is not available.");
    return;
  }

  bool accepted = false;
  const QString text = QInputDialog::getText(
    nullptr, title, "Names, separated by commas (e.g. office, büro):",
    QLineEdit::Normal, "", &accepted);
  if (!accepted) {
    return;
  }

  auto request = std::make_shared<arips_semantic_map_msgs::srv::AddLocation::Request>();
  for (const QString & name : text.split(',', Qt::SkipEmptyParts)) {
    if (!name.trimmed().isEmpty()) {
      request->location.names.push_back(name.trimmed().toStdString());
    }
  }
  request->location.position.x = x;
  request->location.position.y = y;
  request->location.yaw_deg = theta * 180.0 / 3.14159265358979323846;

  client_->async_send_request(
    request,
    [this](rclcpp::Client<arips_semantic_map_msgs::srv::AddLocation>::SharedFuture future) {
      const auto response = future.get();
      if (!response->success) {
        const QString error = QString::fromStdString(response->error_message);
        QTimer::singleShot(0, this, [error]() {
          QMessageBox::warning(nullptr, "Add location", error);
        });
      }
    });
}

}  // namespace arips_semantic_map_rviz

PLUGINLIB_EXPORT_CLASS(arips_semantic_map_rviz::AddLocationTool, rviz_common::Tool)
