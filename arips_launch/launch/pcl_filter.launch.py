"""Downsample the Kinect cloud, then remove isolated and statistical outliers."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    params = PathJoinSubstitution([FindPackageShare('arips_launch'), 'params', 'pcl_filter.yaml'])
    return LaunchDescription([
        DeclareLaunchArgument('input', default_value='/kinect/points2'),
        DeclareLaunchArgument('output', default_value='/kinect/points2_filtered'),
        ComposableNodeContainer(
            name='pcl_filters',
            namespace='',
            package='rclcpp_components',
            executable='component_container',
            output='screen',
            composable_node_descriptions=[
                # Kinect marks missing depth with NaNs. VoxelGrid skips them and
                # produces an unorganized cloud for PCL's neighbor searches.
                ComposableNode(
                    package='pcl_ros',
                    extra_arguments=[{'use_intra_process_comms': True}],
                    plugin='pcl_ros::VoxelGrid',
                    name='voxel_grid',
                    parameters=[params],
                    remappings=[('input', LaunchConfiguration('input')),
                                ('output', 'pcl_filters/voxel')],
                ),
                ComposableNode(
                    package='pcl_ros',
                    extra_arguments=[{'use_intra_process_comms': True}],
                    plugin='pcl_ros::RadiusOutlierRemoval',
                    name='radius_outlier_removal',
                    parameters=[params],
                    remappings=[('input', 'pcl_filters/voxel'),
                                ('output', 'pcl_filters/radius')],
                ),
                ComposableNode(
                    package='pcl_ros',
                    extra_arguments=[{'use_intra_process_comms': True}],
                    plugin='pcl_ros::StatisticalOutlierRemoval',
                    name='statistical_outlier_removal',
                    parameters=[params],
                    remappings=[('input', 'pcl_filters/radius'),
                                ('output', LaunchConfiguration('output'))],
                ),
            ],
        ),
    ])
