#include <QApplication>
#include <QPushButton>
#include <QLabel>
#include <gtest/gtest.h>
#include <pluginlib/class_loader.hpp>
#include <rviz_common/panel.hpp>

TEST(Panel, LoadsGateAndDiagnostics)
{
  int argc = 1;
  char name[] = "test_panel";
  char * argv[] = {name, nullptr};
  QApplication app(argc, argv);
  pluginlib::ClassLoader<rviz_common::Panel> loader("rviz_common", "rviz_common::Panel");
  auto panel = loader.createSharedInstance("arips_controller/Arips Controller Debugging");
  QStringList labels;
  const auto buttons = panel->findChildren<QPushButton *>();
  ASSERT_EQ(buttons.size(), 2);
  EXPECT_EQ(buttons.back()->text(), "Step");
  EXPECT_TRUE(buttons.back()->isHidden());
  EXPECT_EQ(buttons.front()->text(), "Enable velocity");
  EXPECT_FALSE(buttons.front()->isEnabled());
  for (auto * field : panel->findChildren<QLabel *>()) {
    labels.append(field->text());
  }
  for (const auto * name : {"Near obstacle", "Speed limit", "Lookahead", "Centrifugal",
    "Linear", "Angular", "Waiting", "Cycle interval", "Controller", "TF", "Costmap wait",
    "Simulation", "Publishing", "Scan age", "Static layer", "Obstacle layer", "Inflation layer",
    "Forced refreshes", "Last refresh", "Last brake"})
  {
    EXPECT_TRUE(labels.contains(name)) << name;
  }
}
