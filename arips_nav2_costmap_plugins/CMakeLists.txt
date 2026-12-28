cmake_minimum_required(VERSION 3.20)
project(arips_nav2_costmap_plugins)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(arips_semantic_map_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav2_costmap_2d REQUIRED)
find_package(nav2_ros_common REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)

add_library(${PROJECT_NAME} SHARED
  src/line_rasterizer.cpp
  src/map_clearing_obstacle_layer.cpp
  src/semantic_door_layer.cpp
)

target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
)

target_link_libraries(${PROJECT_NAME} PUBLIC
  arips_semantic_map_msgs::arips_semantic_map_msgs__rosidl_typesupport_cpp
  geometry_msgs::geometry_msgs__rosidl_typesupport_cpp
  nav2_costmap_2d::nav2_costmap_2d_core
  nav2_costmap_2d::layers
  nav2_ros_common::nav2_ros_common
  pluginlib::pluginlib
  rclcpp::rclcpp
  tf2::tf2
  tf2_geometry_msgs::tf2_geometry_msgs
  tf2_ros::tf2_ros
)

pluginlib_export_plugin_description_file(nav2_costmap_2d costmap_plugins.xml)

install(
  TARGETS ${PROJECT_NAME}
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(
  DIRECTORY include/
  DESTINATION include/${PROJECT_NAME}
)

install(
  FILES costmap_plugins.xml
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_line_rasterizer test/test_line_rasterizer.cpp)
  target_link_libraries(test_line_rasterizer ${PROJECT_NAME})

  ament_add_gtest(test_semantic_door_layer test/test_semantic_door_layer.cpp)
  target_link_libraries(test_semantic_door_layer ${PROJECT_NAME})

  ament_add_gtest(test_map_clearing_obstacle_layer test/test_map_clearing_obstacle_layer.cpp)
  target_link_libraries(test_map_clearing_obstacle_layer ${PROJECT_NAME})
endif()

ament_export_include_directories(include/${PROJECT_NAME})
ament_export_libraries(${PROJECT_NAME})
ament_export_targets(export_${PROJECT_NAME})
ament_export_dependencies(
  arips_semantic_map_msgs
  geometry_msgs
  nav2_costmap_2d
  nav2_ros_common
  pluginlib
  rclcpp
  tf2
  tf2_geometry_msgs
  tf2_ros
)

ament_package()
