from copy import deepcopy
import math
from unittest.mock import Mock

from geometry_msgs.msg import TransformStamped, TwistStamped
from nav_msgs.msg import Odometry
import pytest
import rclpy
from rclpy.parameter import Parameter
from rclpy.time import Time

from arips_scripts.compare_trajectories import CompareTrajectories, SampledPath


@pytest.fixture
def simulation(monkeypatch):
    with rclpy.init(args=[]):
        node = CompareTrajectories()
        clock = Mock()
        monkeypatch.setattr(node, 'get_clock', lambda: clock)

        def at(ms):
            clock.now.return_value = Time(nanoseconds=ms * 1_000_000)

        at(0)
        odom = Odometry()
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'arips_wheel_center'
        odom.pose.pose.orientation.w = 1.0
        node._on_odom(odom)
        try:
            yield node, at
        finally:
            node.destroy_node()


def send_command(node, linear=0.0, angular=0.0):
    msg = TwistStamped()
    msg.twist.linear.x = linear
    msg.twist.angular.z = angular
    node._on_command(msg)


def sample(node, at, ms):
    at(ms)
    node._sample_commanded()
    return node._commanded_pose


def set_delay(node, seconds):
    return node.set_parameters_atomically([Parameter('cmd_vel_delay', value=seconds)])


def test_buffered_commands_split_a_late_timer_sample(simulation):
    node, at = simulation
    send_command(node, angular=2.0)
    at(20)
    send_command(node, linear=1.0)
    at(40)
    send_command(node)

    assert sample(node, at, 49) == (0.0, 0.0, 0.0)
    # Rotate from 50 to 70 ms, then drive from 70 to 90 ms.
    assert sample(node, at, 120) == pytest.approx(
        (0.02 * math.cos(0.04), 0.02 * math.sin(0.04), 0.04)
    )


def test_timeout_starts_at_delayed_activation(simulation):
    node, at = simulation
    send_command(node, linear=1.0)

    assert sample(node, at, 525) == pytest.approx((0.475, 0.0, 0.0))
    assert sample(node, at, 600) == pytest.approx((0.5, 0.0, 0.0))


def test_runtime_delay_changes_reschedule_pending_commands(simulation):
    node, at = simulation
    send_command(node, linear=1.0)
    at(20)
    assert set_delay(node, 0.1).successful
    assert sample(node, at, 60) == (0.0, 0.0, 0.0)
    assert set_delay(node, 0.0).successful
    assert sample(node, at, 90) == pytest.approx((0.03, 0.0, 0.0))
    send_command(node)
    assert sample(node, at, 120) == pytest.approx((0.03, 0.0, 0.0))


@pytest.mark.parametrize('invalid_delay', [-0.01, math.inf, math.nan])
def test_rejects_invalid_runtime_delay(simulation, invalid_delay):
    node, _ = simulation
    assert not set_delay(node, invalid_delay).successful
    assert node.get_parameter('cmd_vel_delay').value == 0.05


def test_clock_rewind_discards_active_and_buffered_commands(simulation):
    node, at = simulation
    send_command(node, linear=1.0)
    assert sample(node, at, 60) == pytest.approx((0.01, 0.0, 0.0))
    send_command(node, linear=2.0)
    assert sample(node, at, 10) == pytest.approx((0.01, 0.0, 0.0))
    assert sample(node, at, 150) == pytest.approx((0.01, 0.0, 0.0))


def test_path_samples_by_spacing_or_age_but_ignores_jitter():
    path = SampledPath()
    assert path.append(0.0, 0.0, 0)
    assert path.append(0.03, 0.0, 10_000_000)
    assert not path.append(0.03, 0.01, 109_000_000)
    assert path.append(0.03, 0.01, 110_000_000)
    assert not path.append(0.03, 0.0100001, 300_000_000)


def test_commanded_path_records_final_position_after_short_move(simulation):
    node, at = simulation
    send_command(node, linear=0.2)
    at(30)
    send_command(node)

    # Motion stops at 80 ms, before the next point is eligible by age.
    assert sample(node, at, 90) == pytest.approx((0.006, 0.0, 0.0))
    assert len(node._commanded.points) == 1
    sample(node, at, 100)
    assert [point.x for point in node._commanded.points] == pytest.approx([0.0, 0.006])
    sample(node, at, 250)
    assert len(node._commanded.points) == 2


def test_measured_path_publishes_last_odom_even_if_no_more_messages(simulation, monkeypatch):
    node, at = simulation
    publisher = Mock()
    monkeypatch.setattr(node, '_markers', publisher)
    at(30)
    odom = Odometry()
    odom.header.frame_id = 'odom'
    odom.child_frame_id = 'arips_wheel_center'
    odom.pose.pose.orientation.w = 1.0
    odom.pose.pose.position.y = 0.01
    node._on_odom(odom)
    assert len(node._measured.points) == 1

    at(200)
    node._publish_markers()
    markers = publisher.publish.call_args.args[0]
    measured = next(marker for marker in markers.markers if marker.ns == 'measured')
    assert [point.y for point in measured.points] == pytest.approx([0.0, 0.01])

    at(400)
    node._publish_markers()
    publisher.publish.assert_called_once()


@pytest.mark.parametrize(
    ('axis', 'expected_position', 'height_axis'),
    [('z', (-3.0, 2.0, -0.4), 2), ('x', (-2.0, -0.4, 3.0), 1)],
)
def test_published_markers_transform_parent_history_into_child_frame(
    simulation, monkeypatch, axis, expected_position, height_axis
):
    node, at = simulation
    publisher = Mock()
    monkeypatch.setattr(node, '_markers', publisher)
    at(0)
    node._publish_markers()

    at(30)
    odom = Odometry()
    odom.header.frame_id = 'odom'
    odom.header.stamp.nanosec = 30_000_000
    odom.child_frame_id = 'arips_wheel_center'
    p, q = odom.pose.pose.position, odom.pose.pose.orientation
    p.x, p.y, p.z = 2.0, 3.0, 0.4
    q.w = math.sqrt(0.5)
    setattr(q, axis, math.sqrt(0.5))
    node._on_odom(odom)
    node._publish_markers()

    measured, commanded = publisher.publish.call_args.args[0].markers
    for marker in (measured, commanded):
        assert marker.header.frame_id == odom.child_frame_id
        assert marker.header.stamp == odom.header.stamp
        assert marker.points[0].x == marker.points[0].y == 0.0
        assert getattr(marker.pose.orientation, axis) == pytest.approx(-math.sqrt(0.5))
    p = measured.pose.position
    assert (p.x, p.y, p.z) == pytest.approx(expected_position)
    expected_offset = list(expected_position)
    expected_offset[height_axis] += 0.001
    p = commanded.pose.position
    assert (p.x, p.y, p.z) == pytest.approx(expected_offset)

    # Rotation alone still updates the markers; neither history adds a point.
    counts = len(measured.points), len(commanded.points)
    at(40)
    odom = deepcopy(odom)
    odom.header.stamp.nanosec = 40_000_000
    q = odom.pose.pose.orientation
    setattr(q, axis, 0.0)
    q.w = 1.0
    node._on_odom(odom)
    node._publish_markers()
    measured, commanded = publisher.publish.call_args.args[0].markers
    assert publisher.publish.call_count == 3
    assert (len(measured.points), len(commanded.points)) == counts
    assert measured.pose.orientation.w == 1.0


def test_tf_path_is_published_in_map_without_odometry(monkeypatch):
    with rclpy.init(args=['--ros-args', '-p', 'track_tf:=true']):
        node = CompareTrajectories()
        try:
            publisher = Mock()
            monkeypatch.setattr(node, '_markers', publisher)

            node._sample_tf()
            node._publish_markers()
            publisher.publish.assert_not_called()

            map_to_odom = TransformStamped()
            map_to_odom.header.frame_id = 'map'
            map_to_odom.child_frame_id = 'odom'
            map_to_odom.transform.translation.x = 2.0
            map_to_odom.transform.rotation.w = 1.0
            node._tf_buffer.set_transform_static(map_to_odom, 'test')

            odom_to_base = TransformStamped()
            odom_to_base.header.frame_id = 'odom'
            odom_to_base.child_frame_id = 'arips_wheel_center'
            odom_to_base.transform.translation.y = 1.0
            odom_to_base.transform.rotation.w = 1.0
            node._tf_buffer.set_transform_static(odom_to_base, 'test')
            node._sample_tf()

            map_to_odom.transform.translation.x = 3.0
            node._tf_buffer.set_transform_static(map_to_odom, 'test')
            node._sample_tf()
            node._publish_markers()

            marker, = publisher.publish.call_args.args[0].markers
            assert marker.header.frame_id == 'map'
            assert marker.ns == 'tf'
            assert marker.type == marker.LINE_STRIP
            color = marker.color
            assert (color.r, color.g, color.b, color.a) == (1.0, 1.0, 1.0, 1.0)
            assert [(point.x, point.y) for point in marker.points] == [(2.0, 1.0), (3.0, 1.0)]

            node._sample_tf()
            node._publish_markers()
            publisher.publish.assert_called_once()
        finally:
            node.destroy_node()
