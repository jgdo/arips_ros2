cmake_minimum_required(VERSION 3.20)
project(arips_base_msgs)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/GeoSegment.msg"
  "msg/GeoSegmentProgress.msg"
  DEPENDENCIES builtin_interfaces std_msgs)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
