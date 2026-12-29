from launch import LaunchDescription
from launch_ros.actions import Node


# Actions /object_skills/* with the models they need, for the real robot. In addition the Kinect,
# wrist camera, wrist stereo (arips_launch wrist_stereo.launch.py), move_group and the navigation
# must run. Do not start grasp_ui as well, both command the same arm.
# For Gazebo use arips_gazebo grasping.launch.py skills:=true
def generate_launch_description():
    return LaunchDescription([
        Node(package='object_grasping', executable=executable, output='screen')
        for executable in ('detection_node', 'correspondence_node', 'skill_server')
    ])
