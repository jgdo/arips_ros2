cmake_minimum_required(VERSION 3.20)
project(arips_action_msgs)

find_package(ament_cmake REQUIRED)
find_package(action_msgs REQUIRED)
find_package(arips_semantic_map_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
    "action/CrossDoorStep.action"
    "action/DockAtEdge.action"
    "action/DriveAroundPivot.action"
    "action/DriveForward.action"
    "action/MoveArm.action"
    "action/GrabDoorHandle.action"
    "action/RetreatFromPivot.action"
    "srv/GetDockStartPose.srv"
    "srv/GetDoorGraspingApproachPose.srv"
    "srv/GetDoorGraspingApproachPoseByIndex.srv"
    "srv/GetDoorState.srv"
    "srv/StartBagRecording.srv"
    "srv/StopBagRecording.srv"
    DEPENDENCIES action_msgs arips_semantic_map_msgs builtin_interfaces geometry_msgs
)

ament_export_dependencies(rosidl_default_runtime)

ament_package()