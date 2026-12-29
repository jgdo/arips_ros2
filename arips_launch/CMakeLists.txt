cmake_minimum_required(VERSION 3.20)
project(arips_launch)

find_package(ament_cmake REQUIRED)

install(DIRECTORY launch params config behavior_trees udev
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS scripts/plan_preview scripts/reset_kinect_usb DESTINATION lib/${PROJECT_NAME})

ament_package()
