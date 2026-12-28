#ifndef ARIPS_SEMANTIC_MAP_RVIZ__SEMANTIC_MAP_PANEL_HPP_
#define ARIPS_SEMANTIC_MAP_RVIZ__SEMANTIC_MAP_PANEL_HPP_

#include <memory>

#include <QWidget>

#include <arips_semantic_map_msgs/msg/semantic_map.hpp>
#include <arips_semantic_map_msgs/srv/handle_map_file.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rviz_common/panel.hpp>

class QLabel;
class QLineEdit;

namespace rviz_common
{
class DisplayContext;
class Tool;
}

namespace arips_semantic_map_rviz
{

class AddDoorTool;

class SemanticMapPanel : public rviz_common::Panel
{
  Q_OBJECT

public:
  explicit SemanticMapPanel(QWidget * parent = nullptr);

  void onInitialize() override;
  void load(const rviz_common::Config & config) override;
  void save(rviz_common::Config config) const override;

private Q_SLOTS:
  void loadMap();
  void saveMap();
  void addDoor();
  void addLocation();

private:
  void showStatus(const QString & text, bool is_error);

  QLineEdit * load_path_;
  QLineEdit * save_path_;
  QLabel * status_;
  rviz_common::DisplayContext * context_{nullptr};
  rclcpp::Node::SharedPtr node_;
  rclcpp::Client<arips_semantic_map_msgs::srv::HandleMapFile>::SharedPtr load_client_;
  rclcpp::Subscription<arips_semantic_map_msgs::msg::SemanticMap>::SharedPtr map_sub_;
  arips_semantic_map_msgs::msg::SemanticMap::ConstSharedPtr map_;
  AddDoorTool * add_door_tool_{nullptr};
  rviz_common::Tool * add_location_tool_{nullptr};
};

}  // namespace arips_semantic_map_rviz

#endif  // ARIPS_SEMANTIC_MAP_RVIZ__SEMANTIC_MAP_PANEL_HPP_
