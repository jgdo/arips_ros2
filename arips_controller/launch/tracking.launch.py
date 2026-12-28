"""Run feedback path tracking on /cmd_vel with Stage or an existing robot stack."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.substitutions import IfElseSubstitution, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile, ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    sim = LaunchConfiguration('use_sim_time')
    feedback = IfElseSubstitution(sim, if_value='/odom', else_value='/wheel_odom')
    parameters = ParameterFile(PathJoinSubstitution([
        FindPackageShare('arips_controller'), 'config', 'tracking.yaml',
    ]), allow_substs=True)
    stage = IncludeLaunchDescription(
        PathJoinSubstitution([FindPackageShare('arips_stage'), 'launch', 'stage.launch.py']),
        condition=IfCondition(LaunchConfiguration('start_stage')),
        launch_arguments={key: LaunchConfiguration(key)
                          for key in ('gui', 'rviz', 'odom_drift')}.items(),
    )
    fused_pose = IfElseSubstitution(sim, if_value='false', else_value='true')
    nodes = [
        ('nav2_planner', 'planner_server', 'planner_server'),
        ('nav2_bt_navigator', 'bt_navigator', 'bt_navigator'),
        ('nav2_lifecycle_manager', 'lifecycle_manager', 'lifecycle_manager_navigation'),
    ]
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true', choices=['true', 'false'],
                              description='Set false for navigation on the robot'),
        DeclareLaunchArgument('start_stage', default_value=sim),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('odom_drift', default_value='true'),
        DeclareLaunchArgument('enable_plan_preview', default_value='true'),
        DeclareLaunchArgument(
            'behavior', default_value='navigate_to_pose_replanning',
            choices=['navigate_to_pose', 'navigate_to_pose_replanning'],
            description='Behavior tree: plan again only when the path is blocked, or never'),
        DeclareLaunchArgument(
            'initial_wheel_scale',
            default_value=IfElseSubstitution(sim, if_value='1.0', else_value='1.09'),
            description='Real distance divided by encoder distance, refined while driving'),
        stage,
        Node(
            package='arips_launch', executable='plan_preview',
            condition=IfCondition(LaunchConfiguration('enable_plan_preview')),
            parameters=[{'use_sim_time': ParameterValue(sim, value_type=bool)}], output='screen',
        ),
        Node(
            package='arips_controller', executable='tracking_controller', name='tracking_controller',
            parameters=[parameters, {
                'use_fused_pose': ParameterValue(fused_pose, value_type=bool),
                'FollowPath.initial_wheel_scale': ParameterValue(
                    LaunchConfiguration('initial_wheel_scale'), value_type=float),
            }],
            remappings=[('odom', feedback)], output='screen',
        ),
        *[Node(package=pkg, executable=exe, name=name, parameters=[parameters],
               output='screen') for pkg, exe, name in nodes],
    ])
