"""Launch the Azure Kinect DK driver and point cloud filters over SSH or locally.

The Azure Kinect depth engine needs an OpenGL context, which requires DISPLAY
and XAUTHORITY of the local graphical (Xwayland/mutter) session. Over ssh these
are not set, so they are set here before the driver is started.

The driver starts once reset_kinect_usb has made sure that the Kinect is connected
over USB 3, which often fails after the base power is switched on.
"""

import glob
import os

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    IncludeLaunchDescription,
    LogInfo,
    RegisterEventHandler,
    SetEnvironmentVariable,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackagePrefix, FindPackageShare


def _find_xauthority():
    pattern = f'/run/user/{os.getuid()}/.mutter-Xwaylandauth.*'
    files = sorted(glob.glob(pattern))
    return files[0] if files else None


def generate_launch_description():
    actions = [
        DeclareLaunchArgument('fps', default_value='15'),
        DeclareLaunchArgument('depth_mode', default_value='WFOV_2X2BINNED'),
        DeclareLaunchArgument('color_resolution', default_value='720P'),
        DeclareLaunchArgument('display', default_value=':0',
                              description='X display of the local session'),
    ]

    # Always point to the local graphical session (needed over ssh).
    actions.append(SetEnvironmentVariable('DISPLAY', LaunchConfiguration('display')))

    xauth = _find_xauthority()
    if xauth:
        actions.append(SetEnvironmentVariable('XAUTHORITY', xauth))
    elif not os.environ.get('XAUTHORITY'):
        actions.append(LogInfo(msg='WARNING: no .mutter-Xwaylandauth.* file found in '
                                   f'/run/user/{os.getuid()}; XAUTHORITY not set '
                                   '(is a user session logged in?)'))

    # The driver node is started directly instead of including the driver's
    # driver.launch.py: that file also starts a robot_state_publisher and a
    # joint_state_publisher with a kinect-only URDF, which overwrite the arips
    # /robot_description and /joint_states. The camera_base -> sensor frames
    # are broadcast by the driver node itself.
    driver = Node(
        package='azure_kinect_ros_driver',
        executable='node',
        namespace='kinect',
        output='screen',
        parameters=[{
            'fps': ParameterValue(LaunchConfiguration('fps'), value_type=int),
            'depth_mode': LaunchConfiguration('depth_mode'),
            'color_enabled': True,
            'color_resolution': LaunchConfiguration('color_resolution'),
            'point_cloud': True,
            'rgb_point_cloud': False,
            'point_cloud_in_depth_frame': True,
        }],
    )

    point_cloud_filter = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('arips_launch'),
                'launch',
                'pcl_filter.launch.py',
            ]),
        ),
    )

    usb_reset = ExecuteProcess(
        cmd=[PathJoinSubstitution([
            FindPackagePrefix('arips_launch'), 'lib', 'arips_launch', 'reset_kinect_usb'])],
        name='reset_kinect_usb',
        output='screen',
    )

    def on_usb_reset_exit(event, context):
        if context.is_shutdown:
            return None
        if event.returncode == 0:
            return [driver, point_cloud_filter]
        return [EmitEvent(event=Shutdown(reason='the Kinect is not available on USB 3'))]

    actions.append(RegisterEventHandler(
        OnProcessExit(target_action=usb_reset, on_exit=on_usb_reset_exit)))
    actions.append(usb_reset)

    return LaunchDescription(actions)
