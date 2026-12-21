"""Start gated segmented pursuit with simulated or system time."""

from pathlib import Path
from tempfile import NamedTemporaryFile

from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler,
)
from launch.event_handlers import OnShutdown
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
import yaml


def launch_navigation(context):
    use_sim_time = LaunchConfiguration('use_sim_time')
    # RewrittenYaml handles scalar overrides, but plugin_lib_names is a list.
    source = get_package_share_path('arips_launch') / 'params' / 'nav2.yaml'
    params = yaml.safe_load(source.read_text())
    controller = params['controller_server']['ros__parameters']
    controller['failure_tolerance'] = 10.0
    controller['FollowPath'] = {
        'plugin': 'arips_controller::Controller',
        'enable_diagnostics': True,
        'max_vel': 0.3,
        'lin_decelleration': 0.1,
        'min_vel': 0.04,
        'goal_crawl_distance': 0.04,
        'segment_end_crawl_distance': 0.05,
        'max_rot_vel': 1.5,
        'max_centrifugal_accel': 0.2,
        'lookahead_dist': 0.20,
        'lookahead_dist_close_obstacle': 0.12,
        'close_obstacle_cost_threshold': 0,
        'collision_lookahead_time': 1.5,
        'lookahead_collision_halfing': 2,
        'segment_yaw_tolerance': 0.025,  # Inside the Stage goal checker's 0.035 rad.
        'control_latency': 0.05,
        'speed_indicator_lookahead_time': 0.5,
    }
    # The controller owns all direction changes and pivots.
    controller['PathHandler'] = {
        'plugin': 'nav2_controller::FeasiblePathHandler',
        'enforce_path_inversion': False,
        'enforce_path_rotation': False,
    }
    params['collision_monitor']['ros__parameters']['cmd_vel_out_topic'] = (
        '/arips_controller/cmd_vel_in')
    # Docking publishes directly to cmd_vel. Leave this unused server unconfigured.
    params['lifecycle_manager_navigation']['ros__parameters']['node_names'].remove('docking_server')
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
        Node(
            package='arips_controller', executable='velocity_gate',
            parameters=[{'use_sim_time': ParameterValue(use_sim_time, value_type=bool)}],
            output='screen'),
        IncludeLaunchDescription(
            PathJoinSubstitution([FindPackageShare('arips_launch'), 'launch', 'nav2.launch.py']),
            launch_arguments={
                'params_file': stage_params.name,
                'use_sim_time': use_sim_time,
                'enable_plan_preview': 'true',
            }.items(),
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time', default_value='true',
            description='Use /clock for Stage. Set false for the real robot.'),
        OpaqueFunction(function=launch_navigation),
    ])
