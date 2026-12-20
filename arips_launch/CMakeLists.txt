cmake_minimum_required(VERSION 3.20)
project(arips_launch)

find_package(ament_cmake REQUIRED)
find_package(nav2_controller REQUIRED)
find_package(pluginlib REQUIRED)
find_package(nav2_mppi_controller REQUIRED)

add_library(arips_lattice_tracking_critic SHARED src/lattice_tracking_critic.cpp)
target_compile_features(arips_lattice_tracking_critic PRIVATE cxx_std_20)
target_link_libraries(arips_lattice_tracking_critic PRIVATE
  nav2_mppi_controller::mppi_controller pluginlib::pluginlib)
pluginlib_export_plugin_description_file(nav2_mppi_controller critics.xml)
install(TARGETS arips_lattice_tracking_critic LIBRARY DESTINATION lib)

add_library(arips_rotation_path_handler SHARED src/rotation_path_handler.cpp)
target_link_libraries(arips_rotation_path_handler PRIVATE
  nav2_controller::feasible_path_handler pluginlib::pluginlib)
pluginlib_export_plugin_description_file(nav2_core path_handlers.xml)
install(TARGETS arips_rotation_path_handler LIBRARY DESTINATION lib)

# Keep the installed Nav2 multi-goal recovery tree with our planner selector.
find_package(nav2_bt_navigator REQUIRED)
set(tree_name navigate_through_poses_w_replanning_and_recovery.xml)
set(stock_tree "${nav2_bt_navigator_DIR}/../behavior_trees/${tree_name}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${stock_tree}")
file(READ "${stock_tree}" tree_xml)
string(REPLACE "default_planner=\"GridBased\"" "default_planner=\"SmacPlannerLattice\""
  tree_xml "${tree_xml}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/${tree_name}" "${tree_xml}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/${tree_name}" DESTINATION share/${PROJECT_NAME}/behavior_trees)

install(DIRECTORY launch params config behavior_trees
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS scripts/plan_preview DESTINATION lib/${PROJECT_NAME})

ament_package()
