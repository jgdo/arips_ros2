from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


# Text-prompted object detection, wrist mask matching, wrist stereo and the grasping UI or, with
# skills:=true, the skill server for the simulation started with startup.launch.py. Never both,
# they command the same arm. Needs neither Nav2 nor MoveIt for detection.
def generate_launch_description():
    skills = LaunchConfiguration('skills')
    grasping_parameters = {
        'use_sim_time': True,
        # RGB and depth share the same camera in simulation, so there is no
        # /kinect/depth_to_rgb
        'kinect_depth_topic': '/kinect/depth/image_raw',
        'kinect_info_topic': '/kinect/depth/camera_info',
        # No /kinect/points2 either, the depth image has no lens distortion
        'table_source': 'depth',
        # 8 mm lower than on the real robot (0.01), the simulated fingers otherwise hold only
        # the top of a 4 cm cube, and it slips down by several mm while it is held
        'pick_depth': 0.018,
        # At full speed the arm joints reach the velocity limit of the URDF (1 rad/s). In
        # Gazebo a joint then sometimes ignores its commands and turns on up to its end stop.
        # A late command is enough to reach the limit, so stay well below it.
        'max_velocity_scaling': 0.6,
    }
    return LaunchDescription([
        DeclareLaunchArgument(
            'skills', default_value='false',
            description='Start the action server /object_skills/* instead of grasp_ui'),
        Node(
            package='object_grasping',
            executable='detection_node',
            parameters=[{'use_sim_time': True}],
            output='screen',
        ),
        Node(
            package='object_grasping',
            executable='correspondence_node',
            parameters=[{'use_sim_time': True}],
            output='screen',
        ),
        # As in arips_launch/launch/wrist_stereo.launch.py, but with simulation time
        Node(
            package='xyz_stereo',
            executable='stereo_cloud',
            parameters=[{
                'use_sim_time': True,
                'image': '/wrist_cam/image_rect',
                'camera_info': '/wrist_cam/camera_info',
                'cloud_topic': '/stereo/points',
                'method': 's2m2',
                # The plain simulated gripper is only partly recognized as fixed to the
                # camera. Blacking out just a part of it misleads S2M2: the cube came
                # out flat or the cloud far away. The real camera needs the blackout.
                'blackout': False,
            }],
            output='screen',
        ),
        Node(
            package='object_grasping',
            executable='grasp_ui',
            parameters=[grasping_parameters],
            output='screen',
            condition=UnlessCondition(skills),
        ),
        Node(
            package='object_grasping',
            executable='skill_server',
            parameters=[grasping_parameters],
            output='screen',
            condition=IfCondition(skills),
        ),
        Node(
            package='arips_gazebo',
            executable='show_markers.py',
            parameters=[{'use_sim_time': True}],
            output='screen',
        ),
    ])
