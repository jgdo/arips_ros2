#!/usr/bin/env python3
"""Dock at the table of the lu world and compare the true gap with Gazebo's robot pose.

Needs the simulation (startup.launch.py world:=lu), move_group, arips_actions and
nav2.launch.py. Goals go to /navigate_to_pose like from RViz, one with the tree NavigateAndDock
and then a normal one that leaves the table.
"""
import argparse
from math import atan2, cos, degrees, hypot, pi, radians, remainder, sin
from random import Random
from time import monotonic

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
import rclpy
from rclpy.action import ActionClient
from rclpy.parameter import Parameter

EDGE = -.425  # Table edge, see worlds/lu.sdf.
GOAL = (-.55, -.62)  # Blue arrow in arips_maps/maps/lu_gazebo_grid_table.png.
FRONT, HALF_FLAT = .094, .087  # Front side of the robot around the wheel center.


class Check:
    def __init__(self):
        self.node = rclpy.create_node('check_docking', parameter_overrides=[
            Parameter('use_sim_time', value=True)])
        self.truth = None
        self.node.create_subscription(Odometry, 'odom', self.read, 10)
        self.nav = ActionClient(self.node, NavigateToPose, 'navigate_to_pose')
        self.wait(lambda: self.truth and self.nav.server_is_ready(), 60)

    def read(self, msg):
        p = msg.pose.pose
        self.truth = (p.position.x, p.position.y, 2 * atan2(p.orientation.z, p.orientation.w))

    def wait(self, ready, timeout):
        end = monotonic() + timeout
        while not ready():
            assert monotonic() < end, ('timeout', self.truth)
            rclpy.spin_once(self.node, timeout_sec=.05)

    def drive(self, x, y, yaw, tree='', timeout=120.):
        goal = NavigateToPose.Goal(behavior_tree=tree, pose=PoseStamped())
        goal.pose.header.frame_id = 'map'
        goal.pose.pose.position.x, goal.pose.pose.position.y = x, y
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = sin(yaw/2), cos(yaw/2)
        begin = monotonic()
        # The navigator may still be starting.
        while True:
            future = self.nav.send_goal_async(goal)
            self.wait(future.done, 20)
            if future.result().accepted:
                break
            assert monotonic() - begin < 60, 'rejected'
            pause = monotonic() + 1
            self.wait(lambda: monotonic() > pause, 3)
        future = future.result().get_result_async()
        self.wait(future.done, timeout)
        pause = monotonic() + .5
        self.wait(lambda: monotonic() > pause, 3)
        result = future.result()
        return (result.status == GoalStatus.STATUS_SUCCEEDED, result.result.error_msg,
                monotonic() - begin)

    def leave(self, x, y, yaw, **kwargs):
        ok, message, seconds = self.drive(x, y, yaw, **kwargs)
        off = hypot(self.truth[0] - x, self.truth[1] - y)
        print(f'{"ok  " if ok else "FAIL"} drive to ({x:.2f}, {y:.2f}, {degrees(yaw):.0f} deg): '
              f'{seconds:.0f} s, {100*off:.1f} cm off {message}', flush=True)
        return ok and off < .1

    def dock(self, heading):
        ok, message, seconds = self.drive(*GOAL, radians(heading), tree='NavigateAndDock')
        x, y, yaw = self.truth
        gap = EDGE - x - max(FRONT * cos(yaw) - s * HALF_FLAT * sin(yaw) for s in (-1, 1))
        turned = degrees(remainder(yaw, 2 * pi))
        ok = ok and -.003 < gap < .01 and abs(turned) < 1 and abs(y - GOAL[1]) < .03
        print(f'{"ok  " if ok else "FAIL"} dock, goal heading {heading:4.0f} deg: gap '
              f'{1000*gap:.1f} mm, angle {turned:.2f} deg, {1000*(y-GOAL[1]):.0f} mm beside the '
              f'goal, {seconds:.0f} s {message}', flush=True)
        return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headings', type=float, nargs='*', default=[0., 10., -10., 20., -20.])
    parser.add_argument('--seed', type=int, default=0, help='selects the start poses')
    parser.add_argument('--door', action='store_true', help='then drive through the door')
    args = parser.parse_args()
    rclpy.init(args=[])
    try:
        check, random = Check(), Random(args.seed)

        def start():
            # The robot can turn on the spot everywhere here
            return random.uniform(-1.6, -1.1), random.uniform(-1.3, 1.), random.uniform(-pi, pi)
        good = [check.leave(*start())]
        for heading in args.headings:
            good.append(check.dock(heading))
            good.append(check.leave(*start()))
        if args.door:
            good.append(check.leave(-1.6, 3.4, 0., timeout=300.))
        print(f'{sum(good)} of {len(good)} passed')
        raise SystemExit(not all(good))
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
