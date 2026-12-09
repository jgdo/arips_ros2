import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory('arips_web_dashboard')
    web_dir = os.path.join(pkg_share, 'web')

    return LaunchDescription([
        DeclareLaunchArgument('port', default_value='8080',
                              description='HTTP port of the dashboard web server'),
        DeclareLaunchArgument('video_port', default_value='8081',
                              description='HTTP port of web_video_server'),
        # rosbridge websocket server on port 9090
        Node(
            package='rosbridge_server',
            executable='rosbridge_websocket.py',
            name='rosbridge_websocket',
            output='screen',
        ),
        # web_video_server for streaming compressed camera images directly
        Node(
            package='web_video_server',
            executable='web_video_server',
            name='web_video_server',
            output='screen',
            parameters=[{
                'port': ParameterValue(LaunchConfiguration('video_port'), value_type=int),
                'address': '0.0.0.0',
                'default_stream_type': 'ros_compressed',
            }],
        ),
        # Simple HTTP server serving the dashboard (default port 8080)
        ExecuteProcess(
            cmd=['python3', '-m', 'http.server', LaunchConfiguration('port'),
                 '--bind', '0.0.0.0',
                 '--directory', web_dir],
            name='web_server',
            output='screen',
        ),
    ])
