cmake_minimum_required(VERSION 3.20)
project(arips_kinect_filter)

# Eigen-heavy filters are prohibitively slow without optimization.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED COMPONENTS common segmentation)
find_package(geometry_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(tf2_ros REQUIRED)

add_executable(ground_filter src/ground_filter.cpp)
target_compile_features(ground_filter PRIVATE cxx_std_20)
target_link_libraries(ground_filter PRIVATE
  Eigen3::Eigen
  pcl_common pcl_segmentation
  ${geometry_msgs_TARGETS}
  ${rclcpp_TARGETS}
  ${sensor_msgs_TARGETS}
  ${tf2_TARGETS}
  ${tf2_eigen_TARGETS}
  ${tf2_ros_TARGETS}
)
install(TARGETS ground_filter DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(cloud_filter_test test/cloud_filter_test.cpp)
  target_compile_features(cloud_filter_test PRIVATE cxx_std_20)
  target_include_directories(cloud_filter_test PRIVATE src)
  target_link_libraries(cloud_filter_test Eigen3::Eigen ${sensor_msgs_TARGETS})
endif()

ament_package()
