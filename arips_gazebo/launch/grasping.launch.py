from launch import LaunchDescription
from launch_ros.actions import Node


# Text-prompted object detection and the grasping UI for the simulation started with
# startup.launch.py. The simulated robot has no wrist camera, so correspondence_node and
# xyz_stereo are left out. Needs neither Nav2 nor MoveIt for detection.
def generate_launch_description():
    return LaunchDescription([
        Node(
            package='object_grasping',
            executable='detection_node',
            parameters=[{'use_sim_time': True}],
            output='screen',
        ),
        Node(
            package='object_grasping',
            executable='grasp_ui',
            parameters=[{
                'use_sim_time': True,
                # RGB and depth share the same camera in simulation, so there is no
                # /kinect/depth_to_rgb
                'kinect_depth_topic': '/kinect/depth/image_raw',
                'kinect_info_topic': '/kinect/depth/camera_info',
                # No /kinect/points2 either, the depth image has no lens distortion
                'table_source': 'depth',
            }],
            output='screen',
        ),
        Node(
            package='arips_gazebo',
            executable='show_markers.py',
            parameters=[{'use_sim_time': True}],
            output='screen',
        ),
    ])
