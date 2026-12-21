"""Start Nav2 for a separately running Stage simulation."""

from pathlib import Path
from tempfile import NamedTemporaryFile

from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnShutdown
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
import yaml


def launch_navigation(context):
    # RewrittenYaml handles scalar overrides, but plugin_lib_names is a list.
    source = get_package_share_path('arips_launch') / 'params' / 'nav2.yaml'
    params = yaml.safe_load(source.read_text())
    navigator = params['bt_navigator']['ros__parameters']
    navigator.pop('plugin_lib_names', None)
    navigator['default_nav_to_pose_bt_xml'] = str(
        get_package_share_path('arips_stage') / 'config' / 'navigate_to_pose.xml')

    with NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as stage_params:
        yaml.safe_dump(params, stage_params)

    def cleanup(context):
        Path(stage_params.name).unlink(missing_ok=True)

    return [
        RegisterEventHandler(OnShutdown(on_shutdown=[OpaqueFunction(function=cleanup)])),
        IncludeLaunchDescription(
            PathJoinSubstitution([FindPackageShare('arips_launch'), 'launch', 'nav2.launch.py']),
            launch_arguments={
                'params_file': stage_params.name,
                'use_sim_time': 'false',
                'enable_plan_preview': 'true',
            }.items(),
        ),
    ]


def generate_launch_description():
    return LaunchDescription([OpaqueFunction(function=launch_navigation)])
