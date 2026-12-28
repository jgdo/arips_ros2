cmake_minimum_required(VERSION 3.20)
project(arips_semantic_map_rviz)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)

find_package(ament_cmake REQUIRED)
find_package(arips_semantic_map_msgs REQUIRED)
find_package(pluginlib REQUIRED)
find_package(Qt6 REQUIRED COMPONENTS Widgets)
find_package(rclcpp REQUIRED)
find_package(rviz_common REQUIRED)
find_package(rviz_default_plugins REQUIRED)
find_package(rviz_rendering REQUIRED)

add_library(${PROJECT_NAME} SHARED
  include/arips_semantic_map_rviz/add_door_tool.hpp
  include/arips_semantic_map_rviz/add_location_tool.hpp
  include/arips_semantic_map_rviz/semantic_map_panel.hpp
  src/add_door_tool.cpp
  src/add_location_tool.cpp
  src/map_file.cpp
  src/semantic_map_panel.cpp
)

target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(${PROJECT_NAME}
  PUBLIC
  Qt6::Widgets
  arips_semantic_map_msgs::arips_semantic_map_msgs__rosidl_typesupport_cpp
  pluginlib::pluginlib
  rclcpp::rclcpp
  rviz_common::rviz_common
  rviz_default_plugins::rviz_default_plugins
  rviz_rendering::rviz_rendering
)

pluginlib_export_plugin_description_file(rviz_common plugin_description.xml)

install(
  TARGETS ${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(
  DIRECTORY include/
  DESTINATION include
)

install(
  FILES plugin_description.xml
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(yaml-cpp REQUIRED)
  ament_add_gtest(test_map_file test/test_map_file.cpp)
  target_link_libraries(test_map_file ${PROJECT_NAME} yaml-cpp::yaml-cpp)
endif()

ament_package()
