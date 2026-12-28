"""Compare measured odometry, integrated /cmd_vel, and an optional map-frame TF path."""

from collections import deque
import math

from geometry_msgs.msg import Point, Pose, Quaternion, TwistStamped
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


MIN_POINT_SPACING = 0.02  # metres, measured from the last stored point
POINT_POSITION_TOLERANCE = 1e-6  # metres
MAX_POINT_AGE_NS = 100_000_000  # 100 ms
INTEGRATION_PERIOD_SEC = 0.005
TF_SAMPLE_PERIOD_SEC = 0.02
NSEC_PER_SEC = 1_000_000_000
CMD_VEL_DELAY_PARAM = 'cmd_vel_delay'


def delay_nanoseconds(seconds):
    nanoseconds = seconds * NSEC_PER_SEC
    if not math.isfinite(nanoseconds) or seconds < 0.0:
        raise ValueError(f'{CMD_VEL_DELAY_PARAM} must be finite and nonnegative')
    return round(nanoseconds)


class SampledPath:
    def __init__(self):
        self.points = []
        self._last_point_ns = None

    def append(self, x, y, now_ns):
        if self.points:
            if now_ns < self._last_point_ns:
                # Don't wait for a rewound ROS clock to catch up to the old timestamp.
                self._last_point_ns = now_ns
            last_point = self.points[-1]
            distance = math.hypot(x - last_point.x, y - last_point.y)
            if distance < MIN_POINT_SPACING and (
                distance <= POINT_POSITION_TOLERANCE
                or now_ns - self._last_point_ns < MAX_POINT_AGE_NS
            ):
                return False
        self.points.append(Point(x=x, y=y))
        self._last_point_ns = now_ns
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


def marker_pose_in_child(odom_pose, height):
    """Express the parent-frame path plane as a pose in the odometry child frame."""
    p, q = odom_pose.position, odom_pose.orientation
    norm = math.hypot(q.x, q.y, q.z, q.w)
    i, j, k, w = -q.x / norm, -q.y / norm, -q.z / norm, q.w / norm

    # Rotate (parent marker origin - child origin) by the inverse quaternion.
    x, y, z = -p.x, -p.y, height - p.z
    u, v, s = 2.0 * (j * z - k * y), 2.0 * (k * x - i * z), 2.0 * (i * y - j * x)
    return Pose(
        position=Point(
            x=x + w * u + j * s - k * v,
            y=y + w * v + k * u - i * s,
            z=z + w * s + i * v - j * u,
        ),
        orientation=Quaternion(x=i, y=j, z=k, w=w),
    )


class CompareTrajectories(Node):
    def __init__(self):
        super().__init__('compare_trajectories')
        timeout = self.declare_parameter('cmd_vel_timeout', 0.5).value
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError('cmd_vel_timeout must be finite and positive')
        self._timeout_ns = round(timeout * NSEC_PER_SEC)
        self._delay_ns = delay_nanoseconds(self.declare_parameter(CMD_VEL_DELAY_PARAM, 0.05).value)
        track_tf = self.declare_parameter(
            'track_tf',
            False,
            ParameterDescriptor(
                description='Record the map-frame trajectory of arips_wheel_center.',
                read_only=True,
            ),
        ).value

        self._odom_frames = None
        self._measured = SampledPath()
        self._latest_odom = None
        self._commanded = SampledPath()
        self._tf_path = SampledPath()
        self._commanded_pose = None
        self._last_update_ns = None
        self._command_until_ns = None
        self._pending_commands = deque()
        self._linear = 0.0
        self._angular = 0.0
        self._dirty = False

        self.add_on_set_parameters_callback(self._validate_parameters)
        self.add_post_set_parameters_callback(self._apply_parameters)
        self._markers = self.create_publisher(
            MarkerArray,
            '/trajectory_comparison',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.create_subscription(TwistStamped, '/cmd_vel', self._on_command, 50)
        self.create_subscription(Odometry, '/odom', self._on_odom, qos_profile_sensor_data)
        self.create_timer(INTEGRATION_PERIOD_SEC, self._sample_commanded)
        if track_tf:
            self._tf_buffer = Buffer(node=self)
            self._tf_listener = TransformListener(self._tf_buffer, self)
            self.create_timer(TF_SAMPLE_PERIOD_SEC, self._sample_tf)
        self.create_timer(0.2, self._publish_markers)

    def _validate_parameters(self, parameters):
        for parameter in parameters:
            if parameter.name == CMD_VEL_DELAY_PARAM:
                try:
                    delay_nanoseconds(parameter.value)
                except ValueError as exc:
                    return SetParametersResult(successful=False, reason=str(exc))
        return SetParametersResult(successful=True)

    def _apply_parameters(self, parameters):
        for parameter in parameters:
            if parameter.name == CMD_VEL_DELAY_PARAM:
                now_ns = self.get_clock().now().nanoseconds
                self._advance_commanded(now_ns)
                self._delay_ns = delay_nanoseconds(parameter.value)
                # Apply the new delay to pending commands without replaying past motion.
                self._advance_commanded(now_ns)

    def _on_odom(self, msg):
        frames = (msg.header.frame_id, msg.child_frame_id)
        pose = msg.pose.pose
        x, y, z = pose.position.x, pose.position.y, pose.position.z
        q = pose.orientation
        norm = math.hypot(q.x, q.y, q.z, q.w)
        if not all(frames) or not all(map(math.isfinite, (x, y, z, norm))) or norm == 0.0:
            return
        now_ns = self.get_clock().now().nanoseconds
        if self._commanded_pose is None:
            i, j, k, w = q.x / norm, q.y / norm, q.z / norm, q.w / norm
            yaw = math.atan2(
                2.0 * (w * k + i * j),
                1.0 - 2.0 * (j * j + k * k),
            )
            self._odom_frames = frames
            self._advance_commanded(now_ns)
            self._commanded_pose = (x, y, yaw)
            self._record_commanded_point(now_ns)
        elif frames != self._odom_frames:
            self.get_logger().warning(
                f'Ignoring odometry frames {frames!r}; recording {self._odom_frames!r}',
                throttle_duration_sec=5.0,
            )
            return
        if self._latest_odom is None or pose != self._latest_odom.pose.pose:
            # The marker pose in the child frame can change even if no point was added.
            self._dirty = True
        self._latest_odom = msg
        self._record_measured_point(now_ns)

    def _record_measured_point(self, now_ns):
        if self._latest_odom is None:
            return
        position = self._latest_odom.pose.pose.position
        if self._measured.append(position.x, position.y, now_ns):
            self._dirty = True

    def _record_commanded_point(self, now_ns):
        if self._commanded_pose is None:
            return
        x, y, _ = self._commanded_pose
        if self._commanded.append(x, y, now_ns):
            self._dirty = True

    def _on_command(self, msg):
        linear, angular = msg.twist.linear.x, msg.twist.angular.z
        if not (math.isfinite(linear) and math.isfinite(angular)):
            return
        now_ns = self.get_clock().now().nanoseconds
        self._advance_commanded(now_ns)
        self._pending_commands.append((now_ns, linear, angular))

    def _sample_commanded(self):
        self._advance_commanded(self.get_clock().now().nanoseconds)

    def _sample_tf(self):
        try:
            transform = self._tf_buffer.lookup_transform('map', 'arips_wheel_center', Time())
        except TransformException:
            return
        position = transform.transform.translation
        now_ns = self.get_clock().now().nanoseconds
        if self._tf_path.append(position.x, position.y, now_ns):
            self._dirty = True

    def _advance_commanded(self, now_ns):
        start_ns = self._last_update_ns
        self._last_update_ns = now_ns
        if start_ns is None:
            return
        if now_ns < start_ns:
            self._pending_commands.clear()
            self._command_until_ns = None
            self._record_commanded_point(now_ns)
            return
        # Split elapsed time at each activation, even when the timer runs late.
        while self._pending_commands:
            received_ns, linear, angular = self._pending_commands[0]
            due_ns = received_ns + self._delay_ns
            if due_ns > now_ns:
                break
            self._pending_commands.popleft()
            activation_ns = max(start_ns, due_ns)
            self._integrate_active_command(start_ns, activation_ns)
            self._record_commanded_point(activation_ns)
            self._linear, self._angular = linear, angular
            self._command_until_ns = activation_ns + self._timeout_ns
            start_ns = activation_ns
        self._integrate_active_command(start_ns, now_ns)
        # A stopped pose can become eligible even when integration no longer moves it.
        self._record_commanded_point(now_ns)

    def _integrate_active_command(self, start_ns, end_ns):
        if self._commanded_pose is None or self._command_until_ns is None:
            return
        active_ns = min(end_ns, self._command_until_ns) - start_ns
        if active_ns <= 0 or (self._linear == 0.0 and self._angular == 0.0):
            return

        self._commanded_pose = integrate_twist(
            *self._commanded_pose, self._linear, self._angular, active_ns / NSEC_PER_SEC
        )

    def _publish_markers(self):
        # An odometry source may stop publishing before its final sample is eligible.
        self._record_measured_point(self.get_clock().now().nanoseconds)
        odom = self._latest_odom
        if not self._dirty:
            return
        markers = MarkerArray()
        if odom is not None:
            for name, points, height, rgb in (
                ('measured', self._measured.points, 0.0, (0.0, 0.7, 1.0)),
                ('commanded', self._commanded.points, 0.001, (1.0, 0.55, 0.0)),
            ):
                marker = Marker()
                marker.header.frame_id = odom.child_frame_id
                marker.header.stamp = odom.header.stamp
                marker.ns = name
                marker.type = Marker.LINE_STRIP
                marker.action = Marker.ADD
                # Keep the history in the parent frame; transform it as a single marker.
                marker.pose = marker_pose_in_child(odom.pose.pose, height)
                marker.scale.x = 0.01
                marker.color.r, marker.color.g, marker.color.b = rgb
                marker.color.a = 1.0
                marker.points = points
                markers.markers.append(marker)
        if self._tf_path.points:
            marker = Marker()
            marker.header.frame_id = 'map'
            marker.ns = 'tf'
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.pose.position.z = 0.002
            marker.scale.x = 0.01
            marker.color.r = marker.color.g = marker.color.b = marker.color.a = 1.0
            marker.points = self._tf_path.points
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
