"""Publishes the map -> odom TF from Stage's ground truth pose.

stage_ros2 reports the robot's true world pose on /ground_truth (in this
stage_ros2 fork; called base_pose_ground_truth in the old ROS 1 stage_ros)
and the drifting odometry estimate on /odom. Because the world file places
the floorplan bitmap in map coordinates, the ground truth pose is the robot
pose in the map frame.

This node computes

    map -> odom = (map -> arips_wheel_center) * inverse(odom -> arips_wheel_center)

from the latest /ground_truth and /odom messages and broadcasts it, so the
odometry drift is corrected exactly like a global localization would.

/localization_error (geometry_msgs/Vector3: x, y, yaw) sets a
persistent error of the estimated pose in the map frame. The robot itself does
not move, so the laser no longer matches the map, as after a wrong correction
of a real localization. stage_ros2's /localization_jump moves the robot instead.
"""

import math

import rclpy
from geometry_msgs.msg import TransformStamped, Vector3
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import TransformBroadcaster

Quaternion = tuple  # (x, y, z, w)
Vector = tuple  # (x, y, z)
Transform = tuple  # (translation: Vector, rotation: Quaternion)


def quat_multiply(q1: Quaternion, q2: Quaternion) -> Quaternion:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


def quat_conjugate(q: Quaternion) -> Quaternion:
    x, y, z, w = q
    return (-x, -y, -z, w)


def quat_rotate(q: Quaternion, v: Vector) -> Vector:
    """Rotates v by q."""
    qv = (v[0], v[1], v[2], 0.0)
    return quat_multiply(quat_multiply(q, qv), quat_conjugate(q))[:3]


def transform_compose(t1: Transform, t2: Transform) -> Transform:
    """Returns the transform t1 * t2 (apply t2 first, then t1)."""
    trans1, rot1 = t1
    trans2, rot2 = t2
    rotated = quat_rotate(rot1, trans2)
    return (
        (trans1[0] + rotated[0], trans1[1] + rotated[1], trans1[2] + rotated[2]),
        quat_multiply(rot1, rot2),
    )


def transform_inverse(t: Transform) -> Transform:
    trans, rot = t
    rot_inv = quat_conjugate(rot)
    return (tuple(-c for c in quat_rotate(rot_inv, trans)), rot_inv)


def pose_to_transform(pose) -> Transform:
    return (
        (pose.position.x, pose.position.y, pose.position.z),
        (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w),
    )


def add_pose_error(pose: Transform, error: tuple) -> Transform:
    """Shifts pose by (x, y) in the map and turns it in place by yaw."""
    (x, y, z), rotation = pose
    dx, dy, yaw = error
    turn = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
    return ((x + dx, y + dy, z), quat_multiply(turn, rotation))


class GroundTruthLocalizer(Node):

    def __init__(self):
        super().__init__('ground_truth_localizer')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('ground_truth_topic', '/ground_truth')
        self.declare_parameter('odom_topic', '/odom')

        self._map_frame = self.get_parameter('map_frame').value
        self._odom_frame = self.get_parameter('odom_frame').value

        self._tf_broadcaster = TransformBroadcaster(self)
        self._map_from_base = None  # latest map -> arips_wheel_center
        self._odom_from_base = None  # latest odom -> arips_wheel_center
        self._stamp = None
        self._odom_stamp = None
        self._error = (0.0, 0.0, 0.0)

        self.create_subscription(
            Odometry, self.get_parameter('ground_truth_topic').value,
            self._on_ground_truth, 10)
        self.create_subscription(
            Odometry, self.get_parameter('odom_topic').value,
            self._on_odom, 10)
        self.create_subscription(Vector3, 'localization_error', self._on_error, 10)

    def _on_error(self, msg: Vector3) -> None:
        self._error = (msg.x, msg.y, msg.z)

    def _on_ground_truth(self, msg: Odometry) -> None:
        self._map_from_base = pose_to_transform(msg.pose.pose)
        self._stamp = msg.header.stamp
        self._publish_map_from_odom()

    def _on_odom(self, msg: Odometry) -> None:
        self._odom_from_base = pose_to_transform(msg.pose.pose)
        self._odom_stamp = msg.header.stamp
        self._publish_map_from_odom()

    def _publish_map_from_odom(self) -> None:
        # Both samples must describe the same simulation tick.
        if self._stamp is None or self._stamp != self._odom_stamp:
            return
        translation, rotation = transform_compose(
            add_pose_error(self._map_from_base, self._error),
            transform_inverse(self._odom_from_base))

        transform = TransformStamped()
        transform.header.stamp = self._stamp
        transform.header.frame_id = self._map_frame
        transform.child_frame_id = self._odom_frame
        transform.transform.translation.x = translation[0]
        transform.transform.translation.y = translation[1]
        transform.transform.translation.z = translation[2]
        transform.transform.rotation.x = rotation[0]
        transform.transform.rotation.y = rotation[1]
        transform.transform.rotation.z = rotation[2]
        transform.transform.rotation.w = rotation[3]
        self._tf_broadcaster.sendTransform(transform)


def main(args=None):
    rclpy.init(args=args)
    node = GroundTruthLocalizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
