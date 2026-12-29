#!/usr/bin/env python3
"""Show the MarkerArray of the grasping UI in the Gazebo GUI.

Only the GUI has these markers, the simulated cameras do not see them. Supports the actions ADD
and DELETEALL and the type CUBE. The odom frame is the Gazebo world frame (ground truth).
"""
import subprocess

import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
import tf2_geometry_msgs
import tf2_ros
from visualization_msgs.msg import Marker, MarkerArray

WORLD_FRAME = 'odom'


def marker_text(marker, pose):
    """gz.msgs.Marker of a CUBE at a world pose."""
    p, q, s, c = pose.position, pose.orientation, marker.scale, marker.color
    color = f'r: {c.r} g: {c.g} b: {c.b} a: {c.a}'
    return (f'marker {{ ns: "{marker.ns}" id: {marker.id} action: ADD_MODIFY type: BOX '
            f'pose {{ position {{ x: {p.x} y: {p.y} z: {p.z} }} '
            f'orientation {{ x: {q.x} y: {q.y} z: {q.z} w: {q.w} }} }} '
            f'scale {{ x: {s.x} y: {s.y} z: {s.z} }} '
            f'material {{ ambient {{ {color} }} diffuse {{ {color} }} }} }}')


class ShowMarkers(Node):
    def __init__(self):
        super().__init__('show_markers')
        self.declare_parameter('topic', '/object_grasping/table_markers')
        self.tf = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.tf, self)
        self.create_subscription(
            MarkerArray, self.get_parameter('topic').value, self.show,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            # show() waits for TF, which must go on in the meantime
            callback_group=MutuallyExclusiveCallbackGroup())

    def show(self, msg):
        texts = []
        for marker in msg.markers:
            if marker.action == Marker.DELETEALL:
                texts.append('marker { action: DELETE_ALL }')
            elif marker.action == Marker.ADD and marker.type == Marker.CUBE:
                try:
                    transform = self.tf.lookup_transform(
                        WORLD_FRAME, marker.header.frame_id,
                        Time.from_msg(marker.header.stamp), Duration(seconds=2.0))
                except tf2_ros.TransformException as error:
                    self.get_logger().error(f'Cannot show the markers: {error}')
                    break
                pose = tf2_geometry_msgs.do_transform_pose(marker.pose, transform)
                texts.append(marker_text(marker, pose))
        self.send(texts)

    def send(self, texts):
        # A call sometimes times out. Every message begins with DELETE_ALL, so repeat it.
        for _ in range(3):
            reply = subprocess.run(
                ['gz', 'service', '-s', '/marker_array', '--reqtype', 'gz.msgs.Marker_V',
                 '--reptype', 'gz.msgs.Boolean', '--timeout', '1500', '--req', ' '.join(texts)],
                capture_output=True, text=True)
            if 'data: true' in reply.stdout:
                return
        self.get_logger().warning(f'Gazebo did not take the markers (GUI not running?): '
                                  f'{reply.stdout.strip()} {reply.stderr.strip()}')


def main():
    rclpy.init()
    executor = MultiThreadedExecutor()
    executor.add_node(ShowMarkers())
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
