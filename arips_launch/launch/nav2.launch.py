"""Navigation: tracking_controller, planner, behavior tree and behaviors.

tracking_controller publishes to /cmd_vel directly. The door actions of arips_actions and
behavior_server send /cmd_vel_nav to velocity_smoother, which forwards it to /cmd_vel.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import IfElseSubstitution, LaunchConfiguration
from launch_ros.actions import LoadComposableNodes, Node
from launch_ros.descriptions import ComposableNode, ParameterFile, ParameterValue
from nav2_common.launch import RewrittenYaml

# package, executable, plugin, node name, remappings
NAV2_NODES = [
    ('nav2_planner', 'planner_server', 'nav2_planner::PlannerServer', 'planner_server', []),
    ('nav2_behaviors', 'behavior_server', 'behavior_server::BehaviorServer', 'behavior_server',
     [('cmd_vel', 'cmd_vel_nav')]),
    ('nav2_velocity_smoother', 'velocity_smoother', 'nav2_velocity_smoother::VelocitySmoother',
     'velocity_smoother', [('cmd_vel', 'cmd_vel_nav'), ('cmd_vel_smoothed', 'cmd_vel')]),
    ('nav2_bt_navigator', 'bt_navigator', 'nav2_bt_navigator::BtNavigator', 'bt_navigator', []),
    ('nav2_lifecycle_manager', 'lifecycle_manager', 'nav2_lifecycle_manager::LifecycleManager',
     'lifecycle_manager_navigation', []),
]


def generate_launch_description():
    package_share = get_package_share_directory('arips_launch')

    use_sim_time = LaunchConfiguration('use_sim_time')
    autostart = LaunchConfiguration('autostart')
    use_respawn = LaunchConfiguration('use_respawn')
    use_composition = LaunchConfiguration('use_composition')

    # The per-node use_sim_time entries of the params file take precedence over parameters of
    # the container, so rewrite them. Otherwise nav2 runs on wall time in the simulation and
    # e.g. the velocity smoother drops the sim time stamped commands of the arips_actions
    # servers as stale.
    params_file = ParameterFile(RewrittenYaml(
        source_file=LaunchConfiguration('params_file'),
        param_rewrites={
            'use_sim_time': use_sim_time,
            'autostart': autostart,
            'default_nav_to_pose_bt_xml': LaunchConfiguration('behavior_tree'),
        },
        value_rewrites={'/odom': LaunchConfiguration('odom_topic')},
        convert_types=True), allow_substs=True)
    sim_time = {'use_sim_time': ParameterValue(use_sim_time, value_type=bool)}

    # A separate process in either case: it is not a component. On the robot it takes the
    # encoder speed from /wheel_odom and the pose from the fused odometry TF.
    tracking_controller = Node(
        package='arips_controller', executable='tracking_controller', name='tracking_controller',
        output='screen', respawn=use_respawn, respawn_delay=2.0,
        parameters=[params_file, {
            'use_fused_pose': ParameterValue(
                IfElseSubstitution(use_sim_time, if_value='false', else_value='true'),
                value_type=bool),
            'FollowPath.initial_wheel_scale': ParameterValue(
                LaunchConfiguration('initial_wheel_scale'), value_type=float),
        }],
        remappings=[('odom', IfElseSubstitution(
            use_sim_time, if_value='/odom', else_value='/wheel_odom'))],
    )

    nodes = [
        Node(condition=UnlessCondition(use_composition),
             package=package, executable=executable, name=name, output='screen',
             respawn=use_respawn, respawn_delay=2.0,
             parameters=[params_file], remappings=remappings)
        for package, executable, _, name, remappings in NAV2_NODES
    ]
    container = Node(
        condition=IfCondition(use_composition),
        package='rclcpp_components',
        executable='component_container',
        name='nav2_container',
        arguments=['--isolated', '--executor-type', 'single-threaded'],
        # The params file must be given to the container too: nodes created inside the
        # components (e.g. the global costmap) only get the container's parameters.
        parameters=[params_file, sim_time],
        output='screen',
    )
    components = LoadComposableNodes(
        condition=IfCondition(use_composition),
        target_container='/nav2_container',
        composable_node_descriptions=[
            ComposableNode(package=package, plugin=plugin, name=name,
                           parameters=[params_file], remappings=remappings)
            for package, _, plugin, name, remappings in NAV2_NODES
        ],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'odom_topic', default_value='/odom',
            description='Odometry of the behavior tree and behaviors (filtered by default)'),
        DeclareLaunchArgument(
            'params_file', default_value=os.path.join(package_share, 'params', 'nav2.yaml'),
            description='Full path to the Nav2 parameters file.'),
        DeclareLaunchArgument(
            'use_sim_time', default_value='false', description='Use simulation time.'),
        DeclareLaunchArgument(
            'autostart', default_value='true',
            description='Automatically activate the Nav2 lifecycle nodes.'),
        DeclareLaunchArgument(
            'use_respawn', default_value='false', description='Respawn Nav2 nodes if they exit.'),
        DeclareLaunchArgument(
            'use_composition', default_value='false',
            description='Run the Nav2 nodes in one component container (one process). With '
                        'separate processes, Fast DDS on this host sometimes never matches some '
                        'endpoints of nodes that start at the same time, which aborts bringup.'),
        DeclareLaunchArgument(
            'behavior_tree',
            default_value=os.path.join(
                package_share, 'behavior_trees', 'door_opening_behavior.xml'),
            description='Behavior tree of NavigateToPose goals'),
        DeclareLaunchArgument(
            'initial_wheel_scale',
            default_value=IfElseSubstitution(use_sim_time, if_value='1.0', else_value='1.09'),
            description='Real distance divided by encoder distance, refined while driving'),
        DeclareLaunchArgument(
            'enable_plan_preview', default_value='true',
            description='Start the planning-only /plan_goal listener.'),
        tracking_controller,
        *nodes,
        container,
        components,
        Node(
            condition=IfCondition(LaunchConfiguration('enable_plan_preview')),
            package='arips_launch', executable='plan_preview',
            parameters=[sim_time], output='screen',
        ),
    ])
