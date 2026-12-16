"""Downsample, denoise, mask the robot and level the Kinect cloud."""

import yaml
from ament_index_python.packages import get_package_share_path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    params = PathJoinSubstitution([FindPackageShare('arips_launch'), 'params', 'pcl_filter.yaml'])
    with (get_package_share_path('arips_launch') / 'params' / 'nav2.yaml').open() as stream:
        costmap = yaml.safe_load(stream)['local_costmap']['local_costmap']['ros__parameters']
    footprint = yaml.safe_load(costmap['footprint'])
    return LaunchDescription([
        DeclareLaunchArgument('input', default_value='/kinect/points2'),
        DeclareLaunchArgument('output', default_value='/kinect/points2_filtered'),
        DeclareLaunchArgument('profile', default_value='false'),
        Node(
            package='arips_kinect_filter',
            executable='ground_filter',
            parameters=[params, {
                'profile': ParameterValue(LaunchConfiguration('profile'), value_type=bool),
                'footprint_frame': costmap['robot_base_frame'],
                'footprint': [float(v) for x, y in footprint for v in (x, y)],
            }],
            remappings=[('/kinect/points2', LaunchConfiguration('input')),
                        ('/kinect/points2_filtered', LaunchConfiguration('output'))],
            output='screen',
        ),
    ])
