#!/usr/bin/python3
# Copyright 2020, EAIBOT
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch_ros.actions import LifecycleNode
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument, ExecuteProcess, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import AndSubstitution, IfElseSubstitution, LaunchConfiguration

import os
import yaml


def generate_launch_description():
    share_dir = get_package_share_directory('arips_launch')
    parameter_file = LaunchConfiguration('params_file')

    params_declare = DeclareLaunchArgument('params_file',
                                           default_value=os.path.join(
                                               share_dir, 'params', 'X4.yaml'),
                                           description='Path to the ROS2 parameters file to use.')
    enable_csm_declare = DeclareLaunchArgument(
        'enable_csm',
        default_value='true',
        description='Start the CSM laser scan matcher.',
    )

    # Updated for ROS2 Jazzy - use 'executable' instead of 'node_executable'
    # and 'name' instead of 'node_name', 'namespace' instead of 'node_namespace'
    driver_node = LifecycleNode(package='ydlidar_ros2_driver',
                                executable='ydlidar_ros2_driver_node',
                                name='ydlidar_ros2_driver_node',
                                output='screen',
                                # emulate_tty=True,
                                parameters=[parameter_file],
                                remappings=[('scan', '/scan_raw')],
                                namespace='/',
                                )
    
    tf2_node = Node(package='tf2_ros',
                    executable='static_transform_publisher',
                    name='static_tf_pub_laser',
                    arguments=['--x', '-0.010', '--y', '0', '--z', '0.165',
                               '--roll', '0', '--pitch', '0', '--yaw', '3.118',
                               '--frame-id', 'base_link', '--child-frame-id', 'laser_frame'],
                    )

    deskew_params = os.path.join(share_dir, 'params', 'laser_deskew.yaml')
    with open(deskew_params) as stream:
        offset = yaml.safe_load(stream)['laser_deskew']['ros__parameters']['scan_time_offset']
    use_corrected = AndSubstitution(LaunchConfiguration('enable_deskew'),
                                    LaunchConfiguration('csm_use_deskewed'))
    fusion_enabled = LaunchConfiguration('enable_odom_fusion')
    # Scope the include: both launches have a different params_file.
    fusion = GroupAction(condition=IfCondition(fusion_enabled), actions=[
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share_dir, 'launch', 'odom_fusion.launch.py')),
            launch_arguments={
                'params_file': os.path.join(share_dir, 'params', 'odom_fusion.yaml'),
                'publish_tf': LaunchConfiguration('publish_tf'),
                'csm_time_offset': IfElseSubstitution(use_corrected, if_value=str(offset), else_value='0.0'),
            }.items()),
    ])
    deskew_node = Node(
        package='arips_odom_fusion', executable='laser_deskew_node',
        name='laser_deskew', output='screen',
        condition=IfCondition(LaunchConfiguration('enable_deskew')),
        parameters=[deskew_params],
    )

    csm_node = Node(
                package='ros2_laser_scan_matcher',
                executable='laser_scan_matcher',
                output='screen',
                remappings=[('scan', IfElseSubstitution(
                    use_corrected, if_value='/dscan', else_value='/scan_raw'))],
                condition=IfCondition(LaunchConfiguration('enable_csm')),
                parameters=[{
                    'publish_odom': '/csm_odom',
                    'publish_tf': False,
                    'base_frame': 'arips_wheel_center',
                    'odom_frame': 'odom',
                    'laser_frame': 'laser_frame'
                }],
            )

    enable_publish_tf = ExecuteProcess(
        condition=IfCondition(AndSubstitution(fusion_enabled, LaunchConfiguration('publish_tf'))),
        cmd=['ros2', 'topic', 'pub', '--times', '3',
               '/enable_publish_tf', 'std_msgs/msg/Bool', 'data: false'],
        output='screen',
    )

    return LaunchDescription([
        params_declare,
        enable_csm_declare,
        DeclareLaunchArgument('enable_deskew', default_value='true',
                              description='Publish /dscan from /scan_raw and wheel odometry.'),
        DeclareLaunchArgument('csm_use_deskewed', default_value='true',
                              description='Use /dscan for CSM instead of /scan_raw.'),
        DeclareLaunchArgument('enable_odom_fusion', default_value='true',
                              description='Start slip detection and the /odom EKF.'),
        DeclareLaunchArgument('publish_tf', default_value='true',
                              description='Let the EKF replace wheel odometry TF.'),
        fusion,
        deskew_node,
        enable_publish_tf,
        driver_node,
        tf2_node,
        csm_node,
    ])