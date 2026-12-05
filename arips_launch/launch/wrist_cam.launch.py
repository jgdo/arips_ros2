"""Launch the Innomaker U20CAM-1080p USB camera and rectify its images.

The device is addressed through its stable /dev/v4l/by-id symlink, so it does
not depend on the /dev/videoN enumeration order.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

DEFAULT_DEVICE = ('/dev/v4l/by-id/'
                  'usb-Innomaker_Innomaker-U20CAM-1080p-S1_SN0001-video-index0')


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('video_device', default_value=DEFAULT_DEVICE,
                              description='V4L2 device of the camera'),
        DeclareLaunchArgument('image_width', default_value='640',
                              description='Image width in pixels'),
        DeclareLaunchArgument('image_height', default_value='480',
                              description='Image height in pixels'),
        DeclareLaunchArgument('framerate', default_value='30.0',
                              description='Camera framerate in FPS'),
        DeclareLaunchArgument('pixel_format', default_value='mjpeg',
                              description='usb_cam pixel format, e.g. mjpeg, yuyv, yuyv2rgb, mjpeg'),
        DeclareLaunchArgument('camera_frame_id', default_value='wrist_cam_link'),
        Node(
            package='usb_cam',
            executable='usb_cam_node_exe',
            name='usb_cam',
            namespace='wrist_cam',
            output='screen',
            parameters=[{
                'video_device': LaunchConfiguration('video_device'),
                'image_width': ParameterValue(LaunchConfiguration('image_width'),
                                              value_type=int),
                'image_height': ParameterValue(LaunchConfiguration('image_height'),
                                               value_type=int),
                'framerate': ParameterValue(LaunchConfiguration('framerate'),
                                            value_type=float),
                'pixel_format': LaunchConfiguration('pixel_format'),
                'frame_id': LaunchConfiguration('camera_frame_id'),
                'camera_name': 'wrist_cam',
                'io_method': 'mmap',
            }],
        ),
        Node(
            package='image_proc',
            executable='rectify_node',
            namespace='wrist_cam',
            output='screen',
            remappings=[
                ('image', 'image_raw'),
            ],
        ),
    ])
