"""Run Stage, localization and the GeoSegment NavigateToPose pipeline."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    parameters = ParameterFile(PathJoinSubstitution([
        FindPackageShare('arips_controller'), 'config', 'stage_segments.yaml',
    ]), allow_substs=True)
    stage = IncludeLaunchDescription(
        PathJoinSubstitution([FindPackageShare('arips_stage'), 'launch', 'stage.launch.py']),
        condition=IfCondition(LaunchConfiguration('start_stage')),
        launch_arguments={key: LaunchConfiguration(key)
                          for key in ('gui', 'rviz', 'odom_drift')}.items(),
    )
    nodes = [
        ('nav2_planner', 'planner_server', 'planner_server'),
        ('arips_controller', 'segment_controller', 'segment_controller'),
        ('nav2_bt_navigator', 'bt_navigator', 'bt_navigator'),
        ('nav2_lifecycle_manager', 'lifecycle_manager', 'lifecycle_manager_navigation'),
    ]
    return LaunchDescription([
        DeclareLaunchArgument('start_stage', default_value='true'),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('odom_drift', default_value='true'),
        DeclareLaunchArgument('enable_plan_preview', default_value='true'),
        stage,
        Node(
            package='arips_launch', executable='plan_preview',
            condition=IfCondition(LaunchConfiguration('enable_plan_preview')),
            parameters=[{'use_sim_time': True}], output='screen',
        ),
        *[Node(package=pkg, executable=exe, name=name, parameters=[parameters],
               output='screen') for pkg, exe, name in nodes],
    ])
