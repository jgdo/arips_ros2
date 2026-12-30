import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction, RegisterEventHandler)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch.utilities import perform_substitutions
from launch_ros.actions import LifecycleNode, Node
from launch_ros.substitutions import FindPackageShare

# Static 2D map (in arips_maps/maps) and semantic map (in arips_semantic_map/maps) per world.
# Their frames match the Gazebo world frame.
WORLD_MAPS = {
    'lu': ('lu_gazebo_nav_map.yaml', 'map_lu.yaml'),
}


def start_maps(context):
    world = perform_substitutions(context, [LaunchConfiguration('world')])
    world = os.path.splitext(os.path.basename(world))[0]
    if world not in WORLD_MAPS:
        return [LogInfo(msg=f"No static map for world '{world}', not starting map server and semantic map")]
    static_map, semantic_map = WORLD_MAPS[world]

    map_server = LifecycleNode(
        package='nav2_map_server',
        executable='map_server',
        name='map_server',
        namespace='',
        output='screen',
        parameters=[{
            'yaml_filename': os.path.join(get_package_share_directory('arips_maps'), 'maps', static_map),
            'use_sim_time': True,
        }],
    )

    lifecycle_manager = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_map',
        output='screen',
        parameters=[{
            'autostart': True,
            'node_names': ['map_server'],
            'use_sim_time': True,
        }],
    )

    semantic_map_server = Node(
        package='arips_semantic_map',
        executable='semantic_map_server',
        name='semantic_map_server',
        output='screen',
        parameters=[{
            'map_file': os.path.join(
                get_package_share_directory('arips_semantic_map'), 'maps', semantic_map),
            'use_sim_time': True,
        }],
    )

    route_graph_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('arips_route_graph'),
                'launch',
                'route_graph.launch.py',
            ])
        )
    )

    return [map_server, lifecycle_manager, semantic_map_server, route_graph_launch]


def start_component_manager(context):
    """With door_open, only once the door is open: the navigation must never see it closed."""
    component_manager = Node(
        package='component_manager',
        executable='component_manager',
        name='component_manager',
        parameters=[{'config_file': os.path.join(
            get_package_share_directory('arips_gazebo'), 'config', 'arips_components_sim.yaml')}],
        output='screen',
    )
    if perform_substitutions(context, [LaunchConfiguration('door_open')]).lower() not in (
            'true', '1'):
        return [component_manager]

    world = perform_substitutions(context, [LaunchConfiguration('world')])
    open_door = Node(
        package='arips_gazebo',
        executable='open_door.py',
        arguments=['--world', os.path.splitext(os.path.basename(world))[0]],
        output='screen',
    )

    def on_exit(event, _):
        if event.returncode == 0:
            return [component_manager]
        return [LogInfo(msg='The door is not open, not starting the component manager and with '
                            'it the navigation. See the output of open_door.py')]

    return [open_door, RegisterEventHandler(OnProcessExit(
        target_action=open_door, on_exit=on_exit))]


# Simulation counterpart of arips_launch/startup.launch.py. The robot description,
# the static TFs and the hardware drivers are replaced by sim.launch.py.
# Localization is replaced by ground truth: odom -> arips_wheel_center is the robot's
# world pose from Gazebo and map -> odom is the identity.
def generate_launch_description():
    sim_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('arips_gazebo'),
                'launch',
                'sim.launch.py',
            ])
        ),
        launch_arguments={
            'world': LaunchConfiguration('world'),
            'gui': LaunchConfiguration('gui'),
        }.items(),
    )

    dashboard_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('arips_web_dashboard'),
                'launch',
                'dashboard.launch.py',
            ])
        ),
        launch_arguments={'port': '8282'}.items(),
    )

    # Language agent behind the chat panel of the dashboard. It only drives once the object
    # skill server runs as well (grasping.launch.py skills:=true).
    rai_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('arips_rai'),
                'launch',
                'arips_rai.launch.py',
            ])
        ),
        launch_arguments={'ui': 'ros', 'use_sim_time': 'true'}.items(),
        condition=IfCondition(LaunchConfiguration('rai')),
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'world',
            default_value='rect',
            description='Name of a world in arips_gazebo/worlds (rect, lu, ...) or path to an SDF file',
        ),
        DeclareLaunchArgument('gui', default_value='true', description='Start the Gazebo GUI'),
        DeclareLaunchArgument(
            'door_open', default_value='false',
            description='Swing the door fully open before the component manager starts'),
        DeclareLaunchArgument(
            'rai', default_value='true',
            description='Start the language agent and its model for the dashboard chat'),

        sim_launch,
        dashboard_launch,
        rai_launch,
        OpaqueFunction(function=start_maps),

        Node(package='tf2_ros',
            executable='static_transform_publisher',
            name='static_tf_pub_map_to_odom',
            arguments=['--frame-id', 'map', '--child-frame-id', 'odom'],
            parameters=[{'use_sim_time': True}],
            output='screen',
        ),

        OpaqueFunction(function=start_component_manager),
    ])
