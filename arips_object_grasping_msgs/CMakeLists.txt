cmake_minimum_required(VERSION 3.20)
project(arips_object_grasping_msgs)

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
    "msg/BoundingBox2D.msg"
    "msg/DetectedObject.msg"
    "srv/DetectObject.srv"
    "srv/MatchCorrespondence.srv"
    "action/DockAtObject.action"
    "action/DriveToViewpoint.action"
    "action/LocateObject.action"
    "action/OpenClaw.action"
    "action/PickObject.action"
    "action/PrepareDrive.action"
    "action/TiltKinect.action"
    DEPENDENCIES geometry_msgs sensor_msgs
)

ament_export_dependencies(rosidl_default_runtime)

ament_package()
