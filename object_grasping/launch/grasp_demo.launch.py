from launch import LaunchDescription
from launch_ros.actions import Node


# The grasping UI with the models it needs, for the real robot. In addition the Kinect, wrist
# camera, wrist stereo (arips_launch wrist_stereo.launch.py), move_group and the navigation
# must run. Do not start skill_server as well, both command the same arm.
# For Gazebo use arips_gazebo grasping.launch.py
def generate_launch_description():
    return LaunchDescription([
        Node(package='object_grasping', executable=executable, output='screen')
        for executable in ('detection_node', 'correspondence_node', 'grasp_ui')
    ])
