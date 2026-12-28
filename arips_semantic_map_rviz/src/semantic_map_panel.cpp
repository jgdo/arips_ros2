#include "arips_semantic_map_rviz/semantic_map_panel.hpp"

#include <memory>
#include <string>

#include <QDir>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QVBoxLayout>

#include <pluginlib/class_list_macros.hpp>
#include <rviz_common/display_context.hpp>
#include <rviz_common/ros_integration/ros_node_abstraction_iface.hpp>
#include <rviz_common/tool.hpp>
#include <rviz_common/tool_manager.hpp>

#include "arips_semantic_map_rviz/add_door_tool.hpp"
#include "arips_semantic_map_rviz/map_file.hpp"

namespace arips_semantic_map_rviz
{

namespace
{
// Tools are stored in the RViz config. Use the stored one instead of adding another at every start.
rviz_common::Tool * findOrAddTool(rviz_common::ToolManager * manager, const QString & class_id)
{
  for (int i = 0; i < manager->numTools(); ++i) {
    if (manager->getTool(i)->getClassId() == class_id) {
      return manager->getTool(i);
    }
  }
  return manager->addTool(class_id);
}
}  // namespace

SemanticMapPanel::SemanticMapPanel(QWidget * parent)
: rviz_common::Panel(parent), load_path_(new QLineEdit(this)), save_path_(new QLineEdit(this)),
  status_(new QLabel(this))
{
  auto * layout = new QVBoxLayout(this);
  layout->setContentsMargins(4, 4, 4, 4);

  // The two paths are on different machines if the map server runs on the robot.
  auto * load_row = new QHBoxLayout();
  load_path_->setPlaceholderText("Path on the map server (robot)");
  auto * load_button = new QPushButton("Load on robot", this);
  load_row->addWidget(load_path_);
  load_row->addWidget(load_button);
  layout->addLayout(load_row);

  auto * save_row = new QHBoxLayout();
  save_path_->setPlaceholderText("Path on this computer");
  auto * save_button = new QPushButton("Save locally", this);
  save_row->addWidget(save_path_);
  save_row->addWidget(save_button);
  layout->addLayout(save_row);

  auto * add_row = new QHBoxLayout();
  auto * add_door_button = new QPushButton("Add door", this);
  auto * add_location_button = new QPushButton("Add location", this);
  add_row->addWidget(add_door_button);
  add_row->addWidget(add_location_button);
  layout->addLayout(add_row);

  status_->setWordWrap(true);
  layout->addWidget(status_);

  connect(load_button, &QPushButton::clicked, this, &SemanticMapPanel::loadMap);
  connect(save_button, &QPushButton::clicked, this, &SemanticMapPanel::saveMap);
  connect(save_path_, &QLineEdit::textEdited, this, [this]() {Q_EMIT configChanged();});
  connect(add_door_button, &QPushButton::clicked, this, &SemanticMapPanel::addDoor);
  connect(add_location_button, &QPushButton::clicked, this, &SemanticMapPanel::addLocation);
}

void SemanticMapPanel::onInitialize()
{
  context_ = getDisplayContext();
  auto node_abstraction = context_->getRosNodeAbstraction().lock();
  if (!node_abstraction) {
    return;
  }

  node_ = node_abstraction->get_raw_node();
  load_client_ = node_->create_client<arips_semantic_map_msgs::srv::HandleMapFile>(
    "/semantic_map_server/load_map");
  map_sub_ = node_->create_subscription<arips_semantic_map_msgs::msg::SemanticMap>(
    "/semantic_map", rclcpp::QoS(1).transient_local(),
    [this](arips_semantic_map_msgs::msg::SemanticMap::ConstSharedPtr map) {map_ = map;});

  auto * tool_manager = context_->getToolManager();
  add_door_tool_ = dynamic_cast<AddDoorTool *>(
    findOrAddTool(tool_manager, "arips_semantic_map_rviz/AddDoorTool"));
  if (add_door_tool_ == nullptr) {
    RCLCPP_ERROR(node_->get_logger(), "Could not create the semantic map Add door tool");
  }
  add_location_tool_ = findOrAddTool(tool_manager, "arips_semantic_map_rviz/AddLocationTool");
  if (add_location_tool_ == nullptr) {
    RCLCPP_ERROR(node_->get_logger(), "Could not create the semantic map Add location tool");
  }
}

void SemanticMapPanel::load(const rviz_common::Config & config)
{
  rviz_common::Panel::load(config);
  QString path;
  if (config.mapGetString("Save path", &path)) {
    save_path_->setText(path);
  }
}

void SemanticMapPanel::save(rviz_common::Config config) const
{
  rviz_common::Panel::save(config);
  config.mapSetValue("Save path", save_path_->text());
}

void SemanticMapPanel::loadMap()
{
  const QString path = load_path_->text().trimmed();
  if (path.isEmpty()) {
    showStatus("Enter a path on the map server first", true);
    return;
  }
  if (!load_client_ || !load_client_->service_is_ready()) {
    showStatus("Could not load: the map server is not available", true);
    return;
  }

  auto request = std::make_shared<arips_semantic_map_msgs::srv::HandleMapFile::Request>();
  request->file_path = path.toStdString();
  load_client_->async_send_request(
    request,
    [this, path](
      rclcpp::Client<arips_semantic_map_msgs::srv::HandleMapFile>::SharedFuture future) {
      const auto response = future.get();
      if (response->success) {
        showStatus("Loaded " + path + " on the map server", false);
      } else {
        showStatus("Could not load: " + QString::fromStdString(response->error_message), true);
      }
    });
}

void SemanticMapPanel::saveMap()
{
  QString path = save_path_->text().trimmed();
  if (path.isEmpty()) {
    showStatus("Enter a path on this computer first", true);
    return;
  }
  if (path.startsWith("~/")) {
    path = QDir::homePath() + path.mid(1);
  }
  path = QDir::current().absoluteFilePath(path);
  if (!map_) {
    showStatus("Could not save: no semantic map received yet", true);
    return;
  }

  const std::string error = writeMapFile(*map_, path.toStdString());
  if (error.empty()) {
    showStatus(
      QString("Saved %1 doors and %2 locations to %3 on this computer")
      .arg(map_->doors.size()).arg(map_->locations.size()).arg(path), false);
  } else {
    showStatus("Could not save " + path + ": " + QString::fromStdString(error), true);
  }
}

void SemanticMapPanel::addDoor()
{
  if (context_ == nullptr || add_door_tool_ == nullptr) {
    showStatus("The Add door tool is unavailable", true);
    return;
  }

  auto * tool_manager = context_->getToolManager();
  add_door_tool_->setReturnTool(tool_manager->getCurrentTool());
  tool_manager->setCurrentTool(add_door_tool_);
}

void SemanticMapPanel::addLocation()
{
  if (context_ == nullptr || add_location_tool_ == nullptr) {
    showStatus("The Add location tool is unavailable", true);
    return;
  }
  context_->getToolManager()->setCurrentTool(add_location_tool_);
}

void SemanticMapPanel::showStatus(const QString & text, bool is_error)
{
  status_->setText(text);
  status_->setStyleSheet(is_error ? "color: #c00000" : "");
  if (node_ && is_error) {
    RCLCPP_WARN(node_->get_logger(), "Semantic map: %s", text.toStdString().c_str());
  } else if (node_) {
    RCLCPP_INFO(node_->get_logger(), "Semantic map: %s", text.toStdString().c_str());
  }
}

}  // namespace arips_semantic_map_rviz

PLUGINLIB_EXPORT_CLASS(arips_semantic_map_rviz::SemanticMapPanel, rviz_common::Panel)
