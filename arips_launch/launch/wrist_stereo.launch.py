"""Launch motion stereo for the rectified wrist camera."""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='xyz_stereo',
            executable='stereo_cloud',
            output='screen',
            parameters=[{
                'image': '/wrist_cam/image_rect',
                'camera_info': '/wrist_cam/camera_info',
                'cloud_topic': '/stereo/points',
                'method': 's2m2',
            }],
        ),
    ])
