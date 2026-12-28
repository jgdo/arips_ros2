"""Run a planning-only regression against the installed Lyrical overlay."""

import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from ament_index_python.packages import get_package_prefix, get_package_share_path
from geometry_msgs.msg import TransformStamped
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState
from nav2_msgs.action import ComputePathToPose
from nav_msgs.msg import OccupancyGrid
import rclpy
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile
from tf2_ros import StaticTransformBroadcaster
import yaml


def make_map():
    grid = OccupancyGrid()
    grid.header.frame_id = 'map'
    grid.info.resolution = 0.05
    grid.info.width = 160
    grid.info.height = 100
    grid.info.origin.orientation.w = 1.0
    # Open space on the left and an enclosed 0.8 m wide aisle on the right.
    grid.data = [
        0 if col < 80 or (112 <= col < 128 and 30 <= row < 70) else 100
        for row in range(grid.info.height) for col in range(grid.info.width)
    ]
    return grid


def wait(node, future):
    rclpy.spin_until_future_complete(node, future, timeout_sec=15)
    assert future.done(), 'Planner timed out'
    return future.result()


def send(node, client, request):
    handle = wait(node, client.send_goal_async(request))
    assert handle.accepted
    return wait(node, handle.get_result_async()).result


def plan(node, client, request):
    result = send(node, client, request)
    assert result.error_code == 0 and result.path.poses, result.error_msg
    poses = [p.pose for p in result.path.poses]
    # Original primitives sample up to one grid diagonal apart.
    for a, b in zip(poses, poses[1:]):
        gap = math.hypot(b.position.x - a.position.x, b.position.y - a.position.y)
        assert gap <= math.sqrt(2) * 0.05 + 1e-5, f'Path jumps {gap:.3f} m'
    return poses


def check_oblique_goal(node, client):
    # A sub-cell goal offset once triggered backtracing of a still-queued node.
    request = ComputePathToPose.Goal()
    request.use_start = True
    request.planner_id = 'SmacPlannerLattice'
    request.start.header.frame_id = request.goal.header.frame_id = 'map'
    request.start.pose.position.x = 1.176774
    request.start.pose.position.y = 3.077408
    request.start.pose.orientation.w = 1.0
    request.goal.pose.position.x = 2.737282
    request.goal.pose.position.y = 1.399223
    request.goal.pose.orientation.z = -0.9057950776838869
    request.goal.pose.orientation.w = 0.4237160337344357
    end = plan(node, client, request)[-1]
    goal = request.goal.pose.position
    assert math.hypot(end.position.x - goal.x, end.position.y - goal.y) < 0.1


def check_turn(node, client, x, narrow, start_y=3.125):
    request = ComputePathToPose.Goal()
    request.use_start = True
    request.planner_id = "SmacPlannerLattice"
    request.start.header.frame_id = request.goal.header.frame_id = 'map'
    request.start.pose.position.x = request.goal.pose.position.x = x
    request.start.pose.position.y = start_y
    request.start.pose.orientation.w = 1.0
    request.goal.pose.position.y = start_y - 1.19
    request.goal.pose.orientation.z = -1.0
    request.goal.pose.orientation.w = 0.0
    poses = plan(node, client, request)
    end = poses[-1]
    assert math.hypot(end.position.x - x, end.position.y - (start_y - 1.19)) < 0.1
    assert abs(end.orientation.z) > 0.9999
    if narrow:
        assert all(abs(p.position.x - x) < 0.4 for p in poses)
    else:
        assert max(p.position.x - x for p in poses) > 0.45
        for a, b in zip(poses, poses[1:]):
            distance = math.hypot(b.position.x - a.position.x, b.position.y - a.position.y)
            dot = a.orientation.z * b.orientation.z + a.orientation.w * b.orientation.w
            angle = 2 * math.acos(min(1.0, abs(dot)))
            assert angle <= distance / 0.35 + 0.001, 'Sharp turn in open space'


def check_occupied_goal(node, client):
    # The padded footprint reaches 0.129 m ahead. The wall starts at x = 4.
    def request(overlap):
        goal = ComputePathToPose.Goal()
        goal.use_start = True
        goal.planner_id = 'SmacPlannerLattice'
        goal.start.header.frame_id = goal.goal.header.frame_id = 'map'
        goal.start.pose.position.x, goal.start.pose.position.y = 2.0, 1.5
        goal.start.pose.orientation.w = goal.goal.pose.orientation.w = 1.0
        goal.goal.pose.position.x, goal.goal.pose.position.y = 4.0 - 0.129 + overlap, 2.5
        return goal

    # A free goal is kept exactly. An occupied one moves away from the wall.
    for overlap, moved in ((-0.06, (0.0, 0.0)), (0.05, (0.03, 0.1))):
        goal = request(overlap)
        end, target = plan(node, client, goal)[-1], goal.goal.pose
        distance = math.hypot(end.position.x - target.position.x,
                              end.position.y - target.position.y)
        print(f'overlap {overlap:.2f} m: goal moved by {distance:.3f} m')
        assert moved[0] - 1e-6 <= distance <= moved[1] + 1e-6
        assert abs(end.orientation.z) < 1e-6, 'Heading changed'
    result = send(node, client, request(0.2))
    assert result.error_code == ComputePathToPose.Result.GOAL_OCCUPIED, result.error_code


def check_tight_goal(node, client):
    """A free goal 6 mm from a wall is reached from any position within a grid cell."""
    for offset in range(0, 50, 5):
        request = ComputePathToPose.Goal()
        request.use_start = True
        request.planner_id = 'SmacPlannerLattice'
        request.start.header.frame_id = request.goal.header.frame_id = 'map'
        request.start.pose.position.x = 2.0 + 0.001 * offset
        request.start.pose.position.y = 1.5
        request.start.pose.orientation.w = request.goal.pose.orientation.w = 1.0
        request.goal.pose.position.x, request.goal.pose.position.y = 4.0 - 0.129 - 0.006, 2.5
        end, goal = plan(node, client, request)[-1].position, request.goal.pose.position
        assert math.hypot(end.x - goal.x, end.y - goal.y) < 1e-6


def run(node, params):
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    publisher = node.create_publisher(OccupancyGrid, 'map', qos)
    publisher.publish(make_map())
    broadcaster = StaticTransformBroadcaster(node)
    transform = TransformStamped()
    transform.header.frame_id = 'map'
    transform.child_frame_id = 'arips_wheel_center'
    transform.transform.translation.x = 2.0
    transform.transform.translation.y = 3.1
    transform.transform.rotation.w = 1.0
    broadcaster.sendTransform(transform)

    binary = Path(get_package_prefix('nav2_planner')) / 'lib/nav2_planner/planner_server'
    with subprocess.Popen([binary, '--ros-args', '--params-file', params]) as server:
        try:
            lifecycle = node.create_client(ChangeState, 'planner_server/change_state')
            assert lifecycle.wait_for_service(timeout_sec=10)
            for transition in (Transition.TRANSITION_CONFIGURE, Transition.TRANSITION_ACTIVATE):
                request = ChangeState.Request()
                request.transition.id = transition
                assert wait(node, lifecycle.call_async(request)).success
            client = ActionClient(node, ComputePathToPose, 'compute_path_to_pose')
            assert client.wait_for_server(timeout_sec=5)
            check_oblique_goal(node, client)
            check_occupied_goal(node, client)
            check_tight_goal(node, client)
            check_turn(node, client, 2.025, narrow=False)
            check_turn(node, client, 6.025, narrow=True)
            check_turn(node, client, 6.0, narrow=True, start_y=3.1)
        finally:
            server.terminate()


def main():
    if os.environ.get('ROS_DOMAIN_ID') != '42':
        raise RuntimeError('Run on isolated ROS_DOMAIN_ID=42')
    root = get_package_share_path('arips_launch')
    source = (root / 'params/nav2.yaml').read_text()
    config = yaml.safe_load(source.replace('$(find-pkg-share arips_launch)', str(root)))
    costmap = config['global_costmap']['global_costmap']['ros__parameters']
    costmap['plugins'] = ['static_layer', 'inflation_layer']
    with TemporaryDirectory() as directory, rclpy.init():
        params = Path(directory) / 'planner.yaml'
        params.write_text(yaml.safe_dump({k: config[k] for k in ('planner_server', 'global_costmap')}))
        run(rclpy.create_node('check_lattice_turns'), params)


if __name__ == '__main__':
    main()
    print('passed')
