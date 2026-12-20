"""Replay a 50 cm diameter U-turn with 50 ms command latency in free space."""

from collections import deque
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

from ament_index_python.packages import get_package_prefix, get_package_share_path
from geometry_msgs.msg import PoseStamped, TransformStamped, TwistStamped
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState, GetState
from nav2_msgs.action import FollowPath
from nav_msgs.msg import Odometry
import rclpy
from rclpy.action import ActionClient
from tf2_ros import TransformBroadcaster
import yaml


RADIUS = 0.25


def wait(node, future, timeout=10):
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
    assert future.done(), 'Controller timed out'
    return future.result()


def replay(node):
    tf = TransformBroadcaster(node)
    odom = node.create_publisher(Odometry, 'odom', 10)
    pending = deque()
    node.create_subscription(
        TwistStamped, 'cmd_vel',
        lambda msg: pending.append((time.monotonic() + 0.05, msg.twist)), 10)
    x = y = yaw = 0.0
    command = TwistStamped().twist
    last = time.monotonic()
    radial_errors = []
    heading_errors = []

    def step():
        nonlocal x, y, yaw, command, last
        now = time.monotonic()
        dt = now - last
        last = now
        x += dt * command.linear.x * math.cos(yaw)
        y += dt * command.linear.x * math.sin(yaw)
        yaw += dt * command.angular.z
        while pending and pending[0][0] <= now:
            command = pending.popleft()[1]
        radial_errors.append(abs(math.hypot(x, RADIUS - y) - RADIUS))
        tangent = math.atan2(x, RADIUS - y)
        heading_errors.append(abs(math.remainder(yaw - tangent, math.tau)))

        transform = TransformStamped()
        transform.header.frame_id = 'odom'
        transform.header.stamp = node.get_clock().now().to_msg()
        transform.child_frame_id = 'arips_wheel_center'
        transform.transform.translation.x = x
        transform.transform.translation.y = y
        transform.transform.rotation.z = math.sin(yaw / 2)
        transform.transform.rotation.w = math.cos(yaw / 2)
        tf.sendTransform(transform)
        msg = Odometry()
        msg.header = transform.header
        msg.child_frame_id = transform.child_frame_id
        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        msg.pose.pose.orientation = transform.transform.rotation
        msg.twist.twist = command
        odom.publish(msg)

    node.create_timer(0.005, step)
    lifecycle = node.create_client(ChangeState, 'controller_server/change_state')
    assert lifecycle.wait_for_service(timeout_sec=10)
    # Wait for discovery in both directions before sending a state change.
    state = node.create_client(GetState, "controller_server/get_state")
    assert state.wait_for_service(timeout_sec=10)
    for _ in range(5):
        ready = state.call_async(GetState.Request())
        rclpy.spin_until_future_complete(node, ready, timeout_sec=1)
        if ready.done():
            break
    assert ready.done()
    for transition in (Transition.TRANSITION_CONFIGURE, Transition.TRANSITION_ACTIVATE):
        request = ChangeState.Request()
        request.transition.id = transition
        assert wait(node, lifecycle.call_async(request)).success
    client = ActionClient(node, FollowPath, 'follow_path')
    assert client.wait_for_server(timeout_sec=5)
    goal = FollowPath.Goal()
    goal.controller_id = 'FollowPath'
    goal.goal_checker_id = 'general_goal_checker'
    goal.path.header.frame_id = 'odom'
    for i in range(17):
        angle = math.pi * i / 16
        pose = PoseStamped()
        pose.header = goal.path.header
        pose.pose.position.x = RADIUS * math.sin(angle)
        pose.pose.position.y = RADIUS * (1 - math.cos(angle))
        pose.pose.orientation.z = math.sin(angle / 2)
        pose.pose.orientation.w = math.cos(angle / 2)
        goal.path.poses.append(pose)
    handle = wait(node, client.send_goal_async(goal))
    assert handle.accepted
    result = wait(node, handle.get_result_async(), 30).result
    assert result.error_code == 0, result.error_msg
    print(f'Peak radial error {max(radial_errors) * 1000:.1f} mm, '
          f'peak tangent error {math.degrees(max(heading_errors)):.1f} degrees')
    assert max(radial_errors) < 0.015
    assert max(heading_errors) < math.radians(6)
    assert math.hypot(x, y - 2 * RADIUS) < 0.03
    assert abs(yaw - math.pi) < 0.035


def main():
    if os.environ.get('ROS_DOMAIN_ID') != '42':
        raise RuntimeError('Run on isolated ROS_DOMAIN_ID=42')
    root = get_package_share_path('arips_launch')
    config = yaml.safe_load((root / 'params/nav2.yaml').read_text())
    config['local_costmap']['local_costmap']['ros__parameters']['plugins'] = ['inflation_layer']
    binary = Path(get_package_prefix('nav2_controller')) / 'lib/nav2_controller/controller_server'
    with TemporaryDirectory() as directory, rclpy.init():
        params = Path(directory) / 'controller.yaml'
        params.write_text(yaml.safe_dump({k: config[k] for k in ('controller_server', 'local_costmap')}))
        with subprocess.Popen([binary, '--ros-args', '--params-file', params]) as server:
            try:
                replay(rclpy.create_node('check_controller_turn'))
            finally:
                server.terminate()


if __name__ == '__main__':
    main()
