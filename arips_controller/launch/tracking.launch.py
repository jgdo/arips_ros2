"""Navigation without doors, with Stage or an existing robot stack.

Runs arips_launch/nav2.launch.py with a behavior tree that only plans and follows a path.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.substitutions import IfElseSubstitution, LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    sim = LaunchConfiguration('use_sim_time')
    stage = IncludeLaunchDescription(
        PathJoinSubstitution([FindPackageShare('arips_stage'), 'launch', 'stage.launch.py']),
        condition=IfCondition(LaunchConfiguration('start_stage')),
        launch_arguments={key: LaunchConfiguration(key)
                          for key in ('gui', 'rviz', 'odom_drift', 'world')}.items(),
    )
    navigation = IncludeLaunchDescription(
        PathJoinSubstitution([FindPackageShare('arips_launch'), 'launch', 'nav2.launch.py']),
        launch_arguments={
            'use_sim_time': sim,
            'enable_plan_preview': LaunchConfiguration('enable_plan_preview'),
            'initial_wheel_scale': LaunchConfiguration('initial_wheel_scale'),
            'behavior_tree': [PathJoinSubstitution([
                FindPackageShare('arips_stage'), 'config', LaunchConfiguration('behavior'),
            ]), '.xml'],
        }.items(),
    )
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true', choices=['true', 'false'],
                              description='Set false for navigation on the robot'),
        DeclareLaunchArgument('start_stage', default_value=sim),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('odom_drift', default_value='true'),
        DeclareLaunchArgument('world', default_value='map_tuning',
                              description='World of arips_stage: map_tuning, lu or lu_gazebo'),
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
        navigation,
    ])
