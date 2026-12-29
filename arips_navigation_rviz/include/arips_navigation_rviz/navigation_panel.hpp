#ifndef ARIPS_NAVIGATION_RVIZ__NAVIGATION_PANEL_HPP_
#define ARIPS_NAVIGATION_RVIZ__NAVIGATION_PANEL_HPP_

#include <memory>

#include <rviz_common/panel.hpp>

class QLabel;
class QPushButton;

namespace arips_navigation_rviz
{

class NavigationClient;

class NavigationPanel : public rviz_common::Panel
{
  Q_OBJECT

public:
  explicit NavigationPanel(QWidget * parent = nullptr);

  void onInitialize() override;

private:
  void updateStatus();

  QLabel * status_;
  QPushButton * cancel_button_;
  std::shared_ptr<NavigationClient> client_;
};

}  // namespace arips_navigation_rviz

#endif  // ARIPS_NAVIGATION_RVIZ__NAVIGATION_PANEL_HPP_
