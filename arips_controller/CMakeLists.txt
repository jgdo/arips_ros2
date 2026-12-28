cmake_minimum_required(VERSION 3.20)
project(arips_controller)
set(CMAKE_CXX_STANDARD 20)
foreach(dep arips_base_msgs nav2_msgs nav2_ros_common rclcpp_action tf2_geometry_msgs ament_cmake arips_controller_msgs nav2_costmap_2d nav2_core pluginlib rcl_interfaces rclcpp rviz_common std_msgs std_srvs geometry_msgs nav_msgs sensor_msgs visualization_msgs)
  find_package(${dep} REQUIRED)
endforeach()
find_package(Qt6 REQUIRED COMPONENTS Widgets)

add_library(arips_controller SHARED src/controller.cpp)
target_link_libraries(arips_controller PRIVATE nav2_core::nav2_core nav2_costmap_2d::nav2_costmap_2d_core pluginlib::pluginlib
  ${rcl_interfaces_TARGETS} ${arips_controller_msgs_TARGETS} ${visualization_msgs_TARGETS} ${nav_msgs_TARGETS})
pluginlib_export_plugin_description_file(nav2_core controller.xml)

add_executable(segment_controller src/segment_controller.cpp)
target_link_libraries(segment_controller PRIVATE nav2_costmap_2d::nav2_costmap_2d_core
  # Lyrical callback groups retain weak references after layer cleanup. Keep
  # their deleters loaded through the costmap node destructor.
  "-Wl,--push-state,--no-as-needed" nav2_costmap_2d::layers "-Wl,--pop-state"
  nav2_ros_common::nav2_ros_common rclcpp_action::rclcpp_action tf2_geometry_msgs::tf2_geometry_msgs
  ${visualization_msgs_TARGETS} ${arips_base_msgs_TARGETS} ${arips_controller_msgs_TARGETS}
  ${nav2_msgs_TARGETS} ${sensor_msgs_TARGETS} ${std_msgs_TARGETS} ${std_srvs_TARGETS})

add_executable(tracking_controller src/tracking_controller.cpp)
target_link_libraries(tracking_controller PRIVATE nav2_costmap_2d::nav2_costmap_2d_core
  # Lyrical callback groups retain weak references after layer cleanup. Keep
  # their deleters loaded through the costmap node destructor.
  "-Wl,--push-state,--no-as-needed" nav2_costmap_2d::layers "-Wl,--pop-state"
  nav2_ros_common::nav2_ros_common rclcpp_action::rclcpp_action tf2_geometry_msgs::tf2_geometry_msgs
  ${visualization_msgs_TARGETS} ${arips_base_msgs_TARGETS} ${arips_controller_msgs_TARGETS}
  ${nav2_msgs_TARGETS} ${sensor_msgs_TARGETS} ${std_msgs_TARGETS} ${std_srvs_TARGETS})

add_executable(velocity_gate src/gate.cpp)
target_link_libraries(velocity_gate PRIVATE rclcpp::rclcpp ${geometry_msgs_TARGETS} ${std_srvs_TARGETS} ${std_msgs_TARGETS})
add_library(arips_gate_panel SHARED src/panel.cpp)
target_link_libraries(arips_gate_panel PRIVATE Qt6::Widgets rviz_common::rviz_common
  pluginlib::pluginlib rclcpp::rclcpp ${std_srvs_TARGETS} ${std_msgs_TARGETS} ${arips_controller_msgs_TARGETS})
pluginlib_export_plugin_description_file(rviz_common panel.xml)

install(TARGETS arips_controller arips_gate_panel LIBRARY DESTINATION lib)
install(TARGETS velocity_gate segment_controller tracking_controller DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_arc_preview test/test_arc_preview.cpp)
  target_link_libraries(test_arc_preview ${visualization_msgs_TARGETS})
  ament_add_gtest(test_indicator test/test_indicator.cpp)
  target_link_libraries(test_indicator ${visualization_msgs_TARGETS})
  ament_add_gtest(test_motion test/test_motion.cpp)
  ament_add_gtest(test_path_tracker test/test_path_tracker.cpp)
  ament_add_gtest(test_biarc test/test_biarc.cpp)
  ament_add_gtest(test_segment_queue test/test_segment_queue.cpp)
  ament_add_gtest(test_parameters test/test_parameters.cpp)
  target_link_libraries(test_parameters rclcpp::rclcpp)
  ament_add_gtest(test_collision test/test_collision.cpp)
  target_link_libraries(test_collision nav2_costmap_2d::nav2_costmap_2d_core)
  ament_add_gtest(test_panel test/test_panel.cpp ENV QT_QPA_PLATFORM=offscreen)
  target_link_libraries(test_panel Qt6::Widgets rviz_common::rviz_common pluginlib::pluginlib)
endif()
include(precise_lattice.cmake)
ament_package()
