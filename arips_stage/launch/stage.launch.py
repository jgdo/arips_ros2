"""Starts the Stage simulation of the ARIPS robot.

TF tree (all in map coordinates, because the world file places the floorplan
bitmap of the map_tuning map in map coordinates):

    map -> odom                  ground_truth_localizer (exact, corrects drift)
    odom -> arips_wheel_center   stage_ros2 (drifting odometry)
    arips_wheel_center -> base_link  static (like startup.launch.py)
    base_link -> robot links     robot_state_publisher
    arips_wheel_center -> laser  stage_ros2 (from the ranger model pose)

The robot takes geometry_msgs/msg/TwistStamped on /cmd_vel, like the real
base. The laser scan is published on /dscan (launch argument scan_topic).
"""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction,
    RegisterEventHandler,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnShutdown
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import LifecycleNode, Node, SetParameter
from launch_ros.substitutions import FindPackageShare

from arips_stage.stage_bitmap import generate_stage_bitmap


def world_file(context):
    """world is a name in arips_stage/worlds or a path to a .world file."""
    world = LaunchConfiguration('world').perform(context)
    worlds_dir = Path(get_package_share_directory('arips_stage')) / 'worlds'
    if os.sep in world or world.endswith('.world'):
        path = Path(world)
    else:
        path = worlds_dir / f'{world}.world'
        if not path.is_file():
            available = sorted(file.stem for file in worlds_dir.glob('*.world'))
            raise RuntimeError(f"Unknown world '{world}', available: {', '.join(available)}")

    actions = []
    if path.resolve() == (worlds_dir / 'map_tuning.world').resolve():
        pgm = Path(get_package_share_directory('arips_maps')) / 'maps' / 'map_tuning.pgm'
        world_dir = TemporaryDirectory(prefix='arips-stage-')
        generated_world = Path(world_dir.name) / path.name
        generate_stage_bitmap(pgm, generated_world.with_name('map_tuning_stage.png'))
        model = path.read_text()
        if not IfCondition(LaunchConfiguration('odom_drift')).evaluate(context):
            model = model.replace('odom_error [0.05 0.0 0.0 0.05]', 'odom_error [0 0 0 0]')
        generated_world.write_text(model)
        path = generated_world

        def cleanup(_context):
            world_dir.cleanup()

        actions.append(RegisterEventHandler(OnShutdown(
            on_shutdown=[OpaqueFunction(function=cleanup)])))

    actions.append(Node(
        package='stage_ros2',
        executable='stage_ros2',
        name='stage',
        output='screen',
        parameters=[{
            'world_file': str(path),
            'odom_interval_ms': 20,
            'ranger_interval_ms': 100,
            'use_stamped_velocity': True,
            'use_geo_segments': True,
            # Publish odom -> arips_wheel_center from the drifting est_pose
            'frame_id_base_link': 'arips_wheel_center',
            'frame_id_odom': 'odom',
            # Ground truth poses are valid in the map frame (see world file)
            'frame_id_world': 'map',
            'enable_gui': LaunchConfiguration('gui').perform(context).lower() in ('true', '1'),
            'enforce_prefixes': False,
            'use_static_transformations': True,
        }],
        remappings=[
            ('base_scan', LaunchConfiguration('scan_topic').perform(context)),
            ('cmd_vel', '/stage/cmd_vel_raw'),
            ('gseg', '/stage/gseg_raw'),
        ],
    ))
    return actions


def generate_launch_description():
    pkg_share = get_package_share_directory('arips_stage')
    map_yaml = os.path.join(
        get_package_share_directory('arips_maps'), 'maps', 'map_tuning.yaml')

    cmd_vel_delay = Node(
        package='arips_stage',
        executable='cmd_vel_delay',
        output='screen',
    )

    static_tf_wheel_center_to_base_link = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_tf_pub_wheel_center_to_footprint',
        arguments=['--x', '-0.116', '--y', '0', '--z', '0',
                   '--roll', '0', '--pitch', '0', '--yaw', '0',
                   '--frame-id', 'arips_wheel_center', '--child-frame-id', 'base_link'],
        output='screen',
    )

    robot_model = GroupAction([
        SetParameter(name='use_sim_time', value=True),
        IncludeLaunchDescription(
            PathJoinSubstitution([
                FindPackageShare('arips_description'), 'launch', 'display.launch.py']),
            launch_arguments={'use_gui': 'false'}.items(),
        ),
    ])

    ground_truth_localizer = Node(
        package='arips_stage',
        executable='ground_truth_localizer',
        name='ground_truth_localizer',
        output='screen',
        parameters=[{'use_sim_time': True}],
    )

    # /map for RViz and Nav2, from the same map the world bitmap was made of
    map_server = LifecycleNode(
        package='nav2_map_server',
        executable='map_server',
        name='map_server',
        namespace='',
        output='screen',
        condition=IfCondition(LaunchConfiguration('map')),
        parameters=[{'yaml_filename': map_yaml, 'use_sim_time': True}],
    )
    lifecycle_manager = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_stage',
        output='screen',
        condition=IfCondition(LaunchConfiguration('map')),
        parameters=[{'node_names': ['map_server'], 'autostart': True, 'use_sim_time': True}],
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        condition=IfCondition(LaunchConfiguration('rviz')),
        arguments=['-d', os.path.join(pkg_share, 'config', 'stage.rviz')],
        parameters=[{'use_sim_time': True}],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'world', default_value='map_tuning',
            description='Name of a world in arips_stage/worlds or path to a .world file'),
        DeclareLaunchArgument(
            'gui', default_value='true', description='Start the Stage window'),
        DeclareLaunchArgument(
            'rviz', default_value='false', description='Start RViz'),
        DeclareLaunchArgument(
            'map', default_value='true',
            description='Publish /map with nav2_map_server from arips_maps'),
        DeclareLaunchArgument(
            'scan_topic', default_value='/dscan',
            description='Topic for the simulated laser scan'),
        DeclareLaunchArgument(
            'odom_drift', default_value='true',
            description='Enable simulated wheel drift in the built-in map_tuning world'),
        OpaqueFunction(function=world_file),
        cmd_vel_delay,
        static_tf_wheel_center_to_base_link,
        robot_model,
        ground_truth_localizer,
        map_server,
        lifecycle_manager,
        rviz,
    ])
