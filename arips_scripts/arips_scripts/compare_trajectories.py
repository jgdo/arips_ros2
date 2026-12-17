"""Compare measured odometry with a planar integration of /cmd_vel."""

import math

from geometry_msgs.msg import Point, TwistStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from visualization_msgs.msg import Marker, MarkerArray


MIN_POINT_SPACING = 0.02  # metres, measured from the last stored point
INTEGRATION_PERIOD_SEC = 0.005
NSEC_PER_SEC = 1_000_000_000


def append_point(path, x, y):
    if path and math.hypot(x - path[-1].x, y - path[-1].y) < MIN_POINT_SPACING:
        return False
    path.append(Point(x=x, y=y))
    return True


def integrate_twist(x, y, yaw, linear, angular, dt):
    """Advance a planar differential-drive pose along a constant-twist arc."""
    half_turn = angular * dt / 2.0
    distance = linear * dt
    if half_turn:
        distance *= math.sin(half_turn) / half_turn
    return (
        x + distance * math.cos(yaw + half_turn),
        y + distance * math.sin(yaw + half_turn),
        math.remainder(yaw + 2.0 * half_turn, math.tau),
    )


class CompareTrajectories(Node):
    def __init__(self):
        super().__init__('compare_trajectories')
        timeout = self.declare_parameter('cmd_vel_timeout', 0.5).value
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError('cmd_vel_timeout must be finite and positive')
        self._timeout_ns = round(timeout * NSEC_PER_SEC)

        self._frame = ''
        self._measured = []
        self._commanded = []
        self._commanded_pose = None
        self._last_update_ns = None
        self._command_until_ns = None
        self._linear = 0.0
        self._angular = 0.0
        self._dirty = False

        self._markers = self.create_publisher(
            MarkerArray,
            '/trajectory_comparison',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.create_subscription(TwistStamped, '/cmd_vel', self._on_command, 50)
        self.create_subscription(Odometry, '/odom', self._on_odom, qos_profile_sensor_data)
        self.create_timer(INTEGRATION_PERIOD_SEC, self._sample_commanded)
        self.create_timer(0.2, self._publish_markers)

    def _on_odom(self, msg):
        frame = msg.header.frame_id
        pose = msg.pose.pose
        x, y = pose.position.x, pose.position.y
        if not frame or not (math.isfinite(x) and math.isfinite(y)):
            return
        if self._commanded_pose is None:
            q = pose.orientation
            yaw = math.atan2(
                2.0 * (q.w * q.z + q.x * q.y),
                1.0 - 2.0 * (q.y * q.y + q.z * q.z),
            )
            if not math.isfinite(yaw):
                return
            self._frame = frame
            self._sample_commanded()
            self._commanded_pose = (x, y, yaw)
            append_point(self._commanded, x, y)
        elif frame != self._frame:
            self.get_logger().warning(
                f'Ignoring odometry in {frame!r}; recording in {self._frame!r}',
                throttle_duration_sec=5.0,
            )
            return
        if append_point(self._measured, x, y):
            self._dirty = True

    def _on_command(self, msg):
        linear, angular = msg.twist.linear.x, msg.twist.angular.z
        if not (math.isfinite(linear) and math.isfinite(angular)):
            return
        now_ns = self.get_clock().now().nanoseconds
        # Finish integrating the old command up to receipt of the new one.
        self._advance_commanded(now_ns)
        self._linear, self._angular = linear, angular
        self._command_until_ns = now_ns + self._timeout_ns

    def _sample_commanded(self):
        self._advance_commanded(self.get_clock().now().nanoseconds)

    def _advance_commanded(self, now_ns):
        start_ns = self._last_update_ns
        self._last_update_ns = now_ns
        if start_ns is None:
            return
        if now_ns < start_ns:
            self._command_until_ns = None
            return
        if self._commanded_pose is None or self._command_until_ns is None:
            return
        # Use elapsed time, not the nominal timer period, to tolerate executor jitter.
        active_ns = min(now_ns, self._command_until_ns) - start_ns
        if active_ns <= 0 or (self._linear == 0.0 and self._angular == 0.0):
            return

        self._commanded_pose = integrate_twist(
            *self._commanded_pose, self._linear, self._angular, active_ns / NSEC_PER_SEC
        )
        x, y, _ = self._commanded_pose
        if append_point(self._commanded, x, y):
            self._dirty = True

    def _publish_markers(self):
        if not self._dirty:
            return
        markers = MarkerArray()
        for name, points, width, height, rgb in (
            ('measured', self._measured, 0.01, 0.0, (0.0, 0.7, 1.0)),
            ('commanded', self._commanded, 0.01, 0.001, (1.0, 0.55, 0.0)),
        ):
            marker = Marker()
            marker.header.frame_id = self._frame
            # The full history is already in this frame; use the latest TF in RViz.
            marker.ns = name
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.pose.position.z = height
            marker.pose.orientation.w = 1.0
            marker.scale.x = width
            marker.color.r, marker.color.g, marker.color.b = rgb
            marker.color.a = 1.0
            marker.points = points
            markers.markers.append(marker)
        self._markers.publish(markers)
        self._dirty = False


def main(args=None):
    rclpy.init(args=args)
    node = CompareTrajectories()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
