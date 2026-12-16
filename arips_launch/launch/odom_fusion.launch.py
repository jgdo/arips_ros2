from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import LifecycleNode, Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    def boolean(name):
        return ParameterValue(LaunchConfiguration(name), value_type=bool)

    params = LaunchConfiguration('params_file')
    clock = {'use_sim_time': boolean('use_sim_time')}
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=PathJoinSubstitution([
            FindPackageShare('arips_launch'), 'params', 'odom_fusion.yaml'])),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('publish_tf', default_value='true',
                              description='Enable only if no other odom TF broadcaster is running'),
        DeclareLaunchArgument('csm_time_offset', default_value='0.0',
                              description='CSM to wheel clock offset in seconds'),
        DeclareLaunchArgument('enable_slip_detection', default_value='true'),
        Node(package='arips_odom_fusion', executable='odom_preprocessor', output='screen',
             parameters=[params, clock, {
                 'enable_slip_detection': boolean('enable_slip_detection'),
                 'csm_time_offset': ParameterValue(LaunchConfiguration('csm_time_offset'), value_type=float),
             }]),
        LifecycleNode(namespace='', autostart=True, package='robot_localization', executable='ekf_node', name='ekf_filter_node',
             output='screen', remappings=[('odometry/filtered', 'odom')],
             parameters=[params, clock, {'publish_tf': boolean('publish_tf')}]),
    ])
