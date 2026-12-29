"""Check DockAtEdge in a fresh, isolated Stage world.

Start tracking.launch.py with gui:=false rviz:=false world:=lu_gazebo for every part. The parts
are independent, so they can run in parallel in separate network namespaces.
"""
import argparse
from math import cos, degrees, pi, radians, remainder, sin

from action_msgs.msg import GoalStatus
from arips_action_msgs.action import DockAtEdge
from arips_action_msgs.srv import GetDockStartPose
from geometry_msgs.msg import Vector3
import numpy as np
import rclpy
from rclpy.action import ActionClient
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32

from check_navigation import error, pose, stamped
from check_tracking import GOOD, TrackingCheck, Walls

FRONT = .094
# Flat wall on the west side of the office.
WALL, ALONG = -2.275, -.7
CODE = DockAtEdge.Result


class DockingCheck(TrackingCheck):
    def __init__(self, node):
        super().__init__(node)
        self.walls = Walls('lu_gazebo')
        self.dock_client = ActionClient(node, DockAtEdge, 'dock_at_edge')
        self.start_client = node.create_client(GetDockStartPose, 'get_dock_start_pose')
        self.pose_error = node.create_publisher(Vector3, 'localization_error', 10)
        self.remaining = None
        self.wait(lambda: self.dock_client.server_is_ready() and
                  self.start_client.service_is_ready() and
                  self.pose_error.get_subscription_count() > 0)

    def dock(self, goal=(0., 0., 0.), **fields):
        self.remaining = None
        future = self.dock_client.send_goal_async(
            DockAtEdge.Goal(pose=stamped(*goal), **fields),
            feedback_callback=lambda m: setattr(self, 'remaining', m.feedback.remaining))
        self.wait(future.done)
        self.dock_handle = future.result()
        assert self.dock_handle.accepted
        return self.dock_handle.get_result_async()

    def start(self, goal):
        self.settle(.7)
        future = self.start_client.call_async(GetDockStartPose.Request(goal=stamped(*goal)))
        return self.result(future)

    def undock(self):
        before = self.current()
        result = self.result(self.dock(undock=True), 15.)
        self.settle(.3)
        mm, deg = error(before, self.current())
        assert result.status == GOOD and abs(mm - 200) < 15 and deg < 1, (result, mm, deg)

    def wall_goal(self, turned):
        # The wheel center turns about the place where it ends.
        return WALL + FRONT + .03, ALONG, pi + radians(turned)

    def docked(self, label, goal, gap, turned, along):
        """Print and check the true result."""
        print(f'{label}: gap {1000*gap:.1f} mm, angle {turned:.2f} deg, '
              f'{1000*along:.0f} mm beside the goal', flush=True)
        assert abs(gap) < .01 and abs(turned) < 1 and abs(along) < .03, label

    def at_wall(self, label, goal):
        x, y, yaw = self.current()
        self.docked(label, goal, x - FRONT - WALL, degrees(remainder(yaw - pi, 2*pi)), y - goal[1])
        print(f'  clearance of the outline {1000*self.walls.clearance((x, y, yaw)):.0f} mm')

    def angles(self, turned):
        for d in turned:
            goal = self.wall_goal(d)
            # Where the behavior tree looks at the edge from.
            self.place((goal[0] - .3*cos(goal[2]), goal[1] - .3*sin(goal[2]), goal[2]))
            res = self.start(goal)
            assert res.edge_found, d
            if abs(d) > 21:
                assert not res.success and 'degrees' in res.error_message
                result = self.result(self.dock(goal), 20.)
                assert result.result.error_code == CODE.WRONG_ANGLE
                assert error(self.current(), goal)[0] > 250
                print(f'{d} deg rejected: {res.error_message}')
                continue
            assert res.success, res.error_message
            start = pose(res.start_pose.pose)
            assert abs(start[0] - WALL - FRONT - .3) < .01, start
            assert abs(start[1] - ALONG) < .015
            assert abs(degrees(remainder(start[2] - pi, 2*pi))) < 1
            self.settle(.1)
            path = self.send([start])  # Planned like DriveTo in the behavior tree.
            assert self.result(path, 40.).status == GOOD
            self.settle(.3)
            result = self.result(self.dock(goal), 25.)
            self.settle(.4)
            assert result.status == GOOD, result
            self.at_wall(f'{d} deg', goal)
            self.undock()
            # Not docked any more, nothing to do.
            held = self.current()
            assert self.result(self.dock(undock=True)).status == GOOD
            assert error(held, self.current())[0] < .1

    def controls(self):
        # No edge near the goal.
        goal = (-1.3, -.7, pi)
        self.place((-1., -.7, pi))
        res = self.start(goal)
        assert res.success and not res.edge_found
        result = self.result(self.dock(goal), 20.)
        assert result.result.error_code == CODE.NO_EDGE
        assert error(self.current(), (-1., -.7, pi))[0] < 1
        print('no edge passed')

        goal = self.wall_goal(0)
        self.place((goal[0] + .3, goal[1], pi))
        future = self.dock(goal)
        self.wait(lambda: self.remaining is not None and 0 < self.remaining < .2)
        # The other action must wait.
        follow = self.follow.send_goal_async(self.follow._action_type.Goal())
        self.wait(follow.done)
        assert not follow.result().accepted
        self.set_paused(True)
        self.settle(.5)
        held = self.current()
        self.settle(.5)
        assert error(held, self.current())[0] < .1 and not future.done()
        self.set_paused(False)
        self.wait(lambda: self.remaining < .08)
        self.result(self.dock_handle.cancel_goal_async())
        assert self.result(future).status == GoalStatus.STATUS_CANCELED
        self.settle(.4)
        held = self.current()
        self.settle(.3)
        assert error(held, self.current())[0] < .1
        print('rejected FollowPath, pause and cancel passed')
        self.undock()
        # Normal navigation goes on.
        goal = (-1.3, 0., pi/2)
        self.report('drive away', self.send([goal]), goal, limit_mm=30.)

    def jumps(self):
        """The localization is wrong by some centimetres and jumps on the way, also at the end."""
        for i in range(3):
            goal = self.wall_goal(0)
            self.pose_error.publish(Vector3())
            self.place((goal[0] + .3, goal[1], pi))
            future = self.dock(goal)
            shifts = [(.03, 0., 0.), (-.03, .02, .02), (.04, -.02, -.02), (0., 0., 0.)]
            for shift, left in zip(shifts, (.25, .12, .04, .02)):
                self.wait(lambda: future.done() or
                          self.remaining is not None and 0 < self.remaining < left)
                assert not future.done()
                self.pose_error.publish(Vector3(x=shift[0], y=shift[1], z=shift[2]))
            result = self.result(future, 20.)
            self.settle(.4)
            assert result.status == GOOD, result
            self.at_wall(f'jumps {i+1}', goal)

    def look(self):
        """Tabletop as the Kinect filter publishes it: voxel means, nothing close to the robot."""
        p = self.in_base(self.box)
        # The camera looks down on the area before the robot.
        p = p[(p[:, 0] > 0) & (p[:, 0] < 1.2) & (abs(p[:, 1]) < .7)]
        side = np.max([abs(p[:, 0]), abs(p[:, 1]),
                       (abs(p[:, 0]) + abs(p[:, 1]) - .297) / 2**.5 + .21], axis=0)
        p = p[side > .23] if len(p) else p
        if len(p):
            _, index = np.unique(np.floor(p / .03).astype(int), axis=0, return_inverse=True)
            index = index.ravel()
            count = np.bincount(index)
            p = np.c_[tuple(np.bincount(index, p[:, i]) / count for i in range(3))]
            self.seen = max(self.truth)
        msg = create_cloud_xyz32(self.truth[max(self.truth)].header, p.tolist())
        msg.header.frame_id = 'base_link'
        self.cloud.publish(msg)

    def table(self, x):
        """An open tabletop that begins at x. The lidar does not see it."""
        a, b = np.meshgrid(np.arange(x, x + .4, .006), np.arange(-1.1, -.3, .006))
        return np.c_[a.ravel(), b.ravel(), np.full(a.size, .7)]

    def kinect(self):
        self.start_kinect(15.)
        edge = -1.1
        goal = (edge - FRONT, ALONG, 0.)
        for d in (0, 12):
            self.box = np.zeros((0, 3))
            self.settle(6.)  # The voxels forget the last table.
            turned = (goal[0], goal[1], radians(d))
            self.place((edge - FRONT - .3, ALONG, radians(d)))
            self.box = self.table(edge)
            assert self.start(turned).edge_found
            result = self.result(self.dock(turned), 25.)
            self.settle(.4)
            assert result.status == GOOD, result
            x, y, yaw = self.current()
            self.docked(f'tabletop, {d} deg', goal, edge - x - FRONT, degrees(yaw), y - ALONG)
            self.undock()

    def kinect_lost(self):
        """The table vanishes, or something stands before it."""
        self.start_kinect(15.)
        edge = -1.1
        goal = (edge - FRONT, ALONG, 0.)
        post = np.array([(edge - .10 + a, ALONG + b, z) for a in np.arange(0, .04, .006)
                         for b in np.arange(-.02, .05, .006) for z in np.arange(.3, .7, .02)])
        for label, change in (('vanished', np.zeros((0, 3))),
                              ('post', np.r_[self.table(edge), post])):
            self.box = np.zeros((0, 3))
            self.settle(6.)
            self.place((edge - FRONT - .3, ALONG, 0.))
            self.box = self.table(edge)
            self.settle(.5)
            future = self.dock(goal)
            self.wait(lambda: self.remaining is not None and 0 < self.remaining < .22)
            self.box = change
            result = self.result(future, 25.).result
            self.settle(.3)
            gap = edge - self.current()[0] - FRONT
            print(f'{label}: error {result.error_code} {result.error_msg}, gap {1000*gap:.0f} mm')
            assert result.error_code in (CODE.NO_EDGE, CODE.BLOCKED) and gap > .10


PARTS = {
    'angles1': lambda c: c.angles((0, 10, -10)),
    'angles2': lambda c: c.angles((20, -20, 30)),
    'controls': DockingCheck.controls,
    'jumps': DockingCheck.jumps,
    'kinect': DockingCheck.kinect,
    'kinect_lost': DockingCheck.kinect_lost,
}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('part', choices=PARTS)
    args = parser.parse_args()
    rclpy.init(args=[])
    try:
        check = DockingCheck(rclpy.create_node('check_docking'))
        try:
            PARTS[args.part](check)
            print(args.part, 'passed')
        finally:
            check.shutdown()
    except KeyboardInterrupt:
        pass
