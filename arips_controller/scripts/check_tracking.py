"""Check the /cmd_vel path tracker in a fresh, isolated Stage world.

Start tracking.launch.py with gui:=false rviz:=false odom_drift:=false for
every part. The parts are independent, so they can run in parallel in
separate network namespaces.
"""
import argparse
from copy import deepcopy
from math import cos, hypot, pi, sin
import os
from pathlib import Path as File
from random import Random

from action_msgs.msg import GoalStatus
from arips_controller_msgs.msg import TrackingDiagnostics
from arips_semantic_map_msgs.msg import Door, SemanticMap
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, TransformStamped, TwistStamped, Vector3
from nav2_msgs.srv import GetCostmap
from nav_msgs.msg import OccupancyGrid, Path
import numpy as np
from PIL import Image
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from tf2_ros import StaticTransformBroadcaster

from check_jumps import JumpCheck
from check_navigation import error, path_errors, pose, stamped
from check_tuning_routes import ROUTES

GOOD = GoalStatus.STATUS_SUCCEEDED

# Walls of the simulated lu worlds, see WORLDS in arips_stage's launch file.
WALLS = {'lu': 'lu_5_okt_2026_lyrical', 'lu_gazebo': 'lu_gazebo_grid'}
# In the booth around the map origin, in front of it, and backed in.
BOOTH, OFFICE, BACKED_IN = (0., 0., 0.), (-1.3, 0., 0.), (-.15, 0., pi)


class Walls:
    """True distance between the robot body and the simulated walls.

    Negative if they overlap. Stage allows that up to about 0.01 m, see arips.inc.
    """

    def __init__(self, world):
        maps = File(get_package_share_directory('arips_maps')) / 'maps'
        grid = np.array(Image.open(maps / f'{WALLS[world]}.pgm'))[::-1] <= 127
        rows, columns = np.nonzero(grid)
        self.cells = np.c_[columns, rows] * .05 + (-9.625, -2.399)
        # Real octagon of the robot, sampled every few millimetres.
        a, b = .21, .087
        corners = np.array([(a, -b), (a, b), (b, a), (-b, a), (-a, b), (-a, -b), (-b, -a), (b, -a)])
        self.body = np.concatenate([
            np.linspace(p, q, 40) for p, q in zip(corners, np.roll(corners, -1, 0))])

    def clearance(self, p):
        gap = self.gap(p)
        inset = 0.
        while not gap and inset < .03:
            inset += .001
            gap = self.gap(p, inset)
        return gap - inset

    def gap(self, p, inset=0.):
        c, s = cos(p[2]), sin(p[2])
        body = (self.body * (1 - inset / .21) - (.116, 0)) @ np.array([(c, s), (-s, c)]) + p[:2]
        near = self.cells[(np.abs(self.cells + .025 - p[:2]) < .6).all(1)]
        gap = np.maximum(np.maximum(near - body[:, None], body[:, None] - near - .05), 0)
        return float(np.hypot(gap[..., 0], gap[..., 1]).min(initial=1.))


class TrackingCheck(JumpCheck):
    def __init__(self, node):
        self.diagnostics, self.commands = [], []
        self.reference = None
        node.create_subscription(TrackingDiagnostics, 'arips_controller/tracking_diagnostics',
                                 self.diagnostics.append, 100)
        node.create_subscription(TwistStamped, 'cmd_vel', self.commands.append, 100)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(Path, 'arips_controller/reference_path',
                                 lambda m: setattr(self, 'reference', m), latched)
        # Costmaps start empty. Wait until both have taken the size of the map.
        self.maps = {}
        for name in ('global_costmap', 'local_costmap'):
            node.create_subscription(OccupancyGrid, f'{name}/costmap',
                                     lambda m, n=name: self.maps.update({n: m}), latched)
        super().__init__(node)
        self.wait(lambda: len(self.maps) == 2 and any(self.maps['local_costmap'].data) and
                  self.maps['global_costmap'].info.origin.position.x != 0, 45)
        self.costmaps = {name: node.create_client(GetCostmap, f'{name}/get_costmap')
                         for name in ('global_costmap', 'local_costmap')}
        self.teleport = node.create_publisher(PoseStamped, 'teleport', 1)
        self.wait(lambda: self.teleport.get_subscription_count() > 0)

    def place(self, start):
        # A single message is occasionally lost.
        for attempt in range(3):
            self.teleport.publish(stamped(*start))
            try:
                self.wait(lambda: all(a < b for a, b in zip(error(self.current(), start), (1., .1))), 3.)
                break
            except TimeoutError:
                print('teleport had no effect, attempt', attempt + 1, flush=True)
        else:
            raise TimeoutError(('teleport', start, self.current()))
        self.settle(.7)

    def moving(self):
        self.wait(lambda: self.commands and self.commands[-1].twist.linear.x != 0)

    def report(self, label, future, goal, shifts=(), interval=1., limit_mm=20., timeout=60.):
        """Wait for the goal. Return the lowest speed relative to the plan."""
        begin = max(self.truth)
        self.diagnostics.clear()
        shift = 0
        next_shift = begin + 8e8
        while not future.done():
            if shift < len(shifts) and max(self.truth) >= next_shift:
                self.shift(*shifts[shift])
                shift += 1
                next_shift += interval * 1e9
            rclpy.spin_once(self.node, timeout_sec=.02)
            assert max(self.truth) - begin < timeout * 1e9, (label, 'timeout', self.current())
        result = future.result()
        self.settle(.3)
        assert result.status == GOOD, (label, result, self.current())
        end = self.reference.poses[-1].pose
        planned_mm, _ = error(pose(end), goal)
        mm, deg = error(self.current(), goal)
        # Skip starting and stopping. In between the robot has to follow
        # the planned speed.
        ratio, slowest, run, leg = 1., 0., 0, None
        for d in self.diagnostics:
            run = run + 1 if d.state == 'Tracking' and d.leg == leg else 0
            leg = d.leg
            if run > 15 and d.remaining > .05 and d.planned_speed > .04:
                value = abs(d.linear_velocity) / d.planned_speed
                if value < ratio:
                    ratio, slowest = value, d.remaining
        truth = [(t, m) for t, m in sorted(self.truth.items()) if t > begin]
        speeds = [hypot(m.twist.twist.linear.x, m.twist.twist.linear.y) for _, m in truth]
        # Stops on the way, including those where a new plan starts with a turn.
        stops, driving = 0, False
        for (_, m), speed in zip(truth, speeds):
            if speed > .06:
                driving = True
            elif speed < .02 and driving:
                stops, driving = stops + 1, False
        times = sorted(d.controller_duration_ms for d in self.diagnostics)
        print(f'{label}: {(truth[-1][0]-begin)*1e-9:.1f} s, goal {mm:.1f} mm {deg:.2f} deg, '
              f'planned end {planned_mm:.3f} mm, lowest speed {100*ratio:.0f}% of plan '
              f'({slowest:.2f} m left), peak {max(speeds):.2f} m/s, shifts {shift}, '
              f'stops {stops}, '
              f'controller {times[len(times)//2]:.1f}/{times[-1]:.1f} ms', flush=True)
        assert planned_mm < .1 and mm <= limit_mm and deg <= 3.1
        assert ratio >= .7
        held = {d.state for d in self.diagnostics} - {
            'Idle', 'Tracking', 'Turning', 'Final orientation', 'Reached goal'}
        assert not held, (label, held)
        return truth

    def routes(self, selected):
        for i in selected:
            start, goal = ROUTES[i]
            self.place(start)
            self.report(f'route {i+1}', self.send([goal]), goal)

    def shapes(self):
        x, y = -1.6, 3.4
        self.place((x, y, 0.))
        paths = {'reverse': [(x, y, 0.), (x-.32, y, 0.)]}
        paths['corner'] = [(x-.32, y, 0.), (x, y, 0.), (x, y, pi/2)]
        paths['pivot'] = [(x, y, pi/2), (x, y, 0.)]
        paths['out and back'] = [(x, y, 0.), (x+.3, y, 0.), (x, y, 0.)]
        bend = [(x, y, 0.)]
        for sign in (1, -1):
            a, b, h = bend[-1]
            for i in range(1, 13):
                t = h + sign*i*.05
                bend.append((a+sign*.1*(sin(t)-sin(h)), b+sign*.1*(cos(h)-cos(t)), t))
        paths['tight S'] = bend
        paths['reverse tight S'] = list(reversed(bend))
        for label, path in paths.items():
            truth = self.report(label, self.send(path), path[-1])
            peak = path_errors(path, [pose(m.pose.pose) for _, m in truth])[-1]
            print(f'  peak deviation {peak:.1f} mm')
            assert peak < 50

    def jumps(self):
        start, goal = ROUTES[0]
        self.place(start)
        shifts = [(.03, .02), (-.03, .01), (.01, -.04), (-.02, .03), (.02, -.02), (0., .03)]
        self.report('straight with shifts', self.send([goal]), goal, shifts, limit_mm=50.)
        start, goal = ROUTES[2]
        self.place(start)
        self.report('bend with shifts', self.send([goal]), goal, shifts, limit_mm=50.)
        # Map progress running ahead of the wheels, as with a wrong wheel scale.
        start, goal = ROUTES[0]
        self.place(start)
        self.report('constant drift', self.send([goal]), goal, [(.01, 0.)]*15, .4, limit_mm=50.)

    def straight(self, length):
        x, y, yaw = self.current()
        goal = (x+length*cos(yaw), y+length*sin(yaw), yaw)
        return self.send([(x, y, yaw), goal]), goal

    def controls(self):
        self.place((-1.9, 3.4, 0.))
        future, goal = self.straight(.7)
        self.moving()
        self.settle(.6)
        self.set_paused(True)
        self.settle(.5)
        held = self.current()
        self.twist.publish(TwistStamped())
        self.settle(.5)
        assert not future.done() and error(held, self.current())[0] < .1
        self.set_paused(False)
        assert self.result(future, 15.).status == GOOD
        self.settle(.3)
        print('pause and resume passed, goal error', error(self.current(), goal))
        assert error(self.current(), goal)[0] < 20

        self.place((-1.9, 3.4, 0.))
        future, _ = self.straight(.7)
        self.moving()
        self.settle(.6)
        assert self.result(self.handle.cancel_goal_async()).goals_canceling
        assert self.result(future).status == GoalStatus.STATUS_CANCELED
        self.settle(.5)
        held = self.current()
        self.settle(.3)
        assert error(held, self.current())[0] < .1
        print('cancel passed')

        # A stop that arrives right after the start still belongs to the last door action.
        future, _ = self.straight(.7)
        self.moving()
        self.twist.publish(TwistStamped())
        self.settle(.8)
        assert not future.done()
        self.twist.publish(TwistStamped())
        assert self.result(future).status == GoalStatus.STATUS_ABORTED
        assert 'takeover' in future.result().result.error_msg
        self.settle(.4)
        print('takeover passed')

        self.place((-1.9, 3.4, 0.))
        old, _ = self.straight(.5)
        self.moving()
        self.settle(.7)
        begin = max(self.truth)
        future, goal = self.straight(.6)
        assert self.result(old).status == GoalStatus.STATUS_ABORTED
        self.settle(.8)
        slowest = min(m.twist.twist.linear.x for t, m in self.truth.items() if t > begin)
        assert self.result(future, 15.).status == GOOD
        self.settle(.3)
        print(f'replacement while moving: slowest {slowest:.2f} m/s, '
              f'goal error {error(self.current(), goal)}')
        assert slowest > .15 and error(self.current(), goal)[0] < 20

    def obstacle(self):
        """Republish the map during a drive, then block the way for a while."""
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        grids = []
        self.node.create_subscription(OccupancyGrid, 'map', grids.append, latched)
        publisher = self.node.create_publisher(OccupancyGrid, 'map', latched)
        self.wait(lambda: grids and publisher.get_subscription_count() > 0)
        original = grids[0]
        start, goal = ROUTES[0]
        self.place(start)
        # Same rate as the periodic map updates of the localization.
        timer = self.node.create_timer(.5, lambda: publisher.publish(original))
        self.report('map refresh', self.send([goal]), goal)
        self.node.destroy_timer(timer)

        self.place(start)
        future = self.send([goal])
        self.moving()
        self.settle(1.5)
        scan = LaserScan(angle_min=pi-.05, angle_max=pi+.05, angle_increment=.01,
                         range_min=.01, range_max=12., ranges=[.50]*11)
        scan.header.frame_id = 'laser'
        # Point the virtual return ahead of the robot, fixed in the map.
        x0 = self.current()[0]
        for _ in range(60):
            scan.ranges = [float(.60 - (self.current()[0] - x0))]*11
            scan.header.stamp = self.truth[max(self.truth)].header.stamp
            self.scan.publish(scan)
            self.settle(.02)
        speeds = [d.obstacle_speed_cap for d in self.diagnostics[-40:]]
        print('virtual obstacle caps', [round(s, 2) for s in speeds[::5]])
        assert any(0 <= s < .3 for s in speeds), 'obstacle ignored'
        result = self.result(future, 25.)
        self.settle(.3)
        print('obstacle: ', result.status, error(self.current(), goal))
        assert result.status == GOOD and error(self.current(), goal)[0] < 20

    def start_kinect(self, rate=10.):
        """Publish what a camera on the robot would see of self.box (map frame)."""
        self.box, self.seen = np.zeros((0, 3)), 0
        self.plans = []
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_subscription(Path, 'arips_controller/reference_path',
                                      self.plans.append, latched)
        self.cloud = self.node.create_publisher(PointCloud2, '/kinect/points2_corrected', 1)
        self.broadcaster = StaticTransformBroadcaster(self.node)
        tf = TransformStamped(child_frame_id='depth_camera_link_corrected')
        tf.header.frame_id = 'base_link'
        tf.transform.translation.z = .9
        tf.transform.rotation.w = 1.
        self.broadcaster.sendTransform(tf)
        # The voxel layer subscribes twice while starting, and discovery may
        # still count the first subscription.
        self.wait(lambda: self.cloud.get_subscription_count() >= 2)
        self.kinect_timer = self.node.create_timer(1 / rate, self.look)
        self.settle(1.)

    def in_base(self, points):
        x, y, yaw = self.current()
        dx, dy = points[:, 0] - x, points[:, 1] - y
        return np.c_[cos(yaw)*dx + sin(yaw)*dy + .116, cos(yaw)*dy - sin(yaw)*dx, points[:, 2]]

    def look(self):
        points = self.in_base(self.box)
        # The camera sees nothing close to the robot or beside its cone.
        far = np.hypot(points[:, 0], points[:, 1])
        points = points[(far > .6) & (abs(np.arctan2(points[:, 1], points[:, 0])) < .65)]
        msg = create_cloud_xyz32(self.truth[max(self.truth)].header, points.tolist())
        msg.header.frame_id = 'base_link'
        self.cloud.publish(msg)
        if len(points):
            self.seen = max(self.truth)

    def marked(self, name, all_cells=False):
        """Is any cell (or are all cells) at the box lethal?"""
        future = self.costmaps[name].call_async(GetCostmap.Request())
        self.wait(future.done)
        grid = future.result().map
        meta = grid.metadata
        cells = np.asarray(grid.data, np.uint8).reshape(meta.size_y, meta.size_x)
        i = ((self.box_place[:, 0] - meta.origin.position.x) / meta.resolution).astype(int)
        j = ((self.box_place[:, 1] - meta.origin.position.y) / meta.resolution).astype(int)
        keep = (i >= 0) & (i < meta.size_x) & (j >= 0) & (j < meta.size_y)
        assert keep.any(), 'box outside ' + name
        lethal = cells[j[keep], i[keep]] == 254
        return bool(lethal.all() if all_cells else lethal.any())

    def show(self, x, y, half=.1):
        side = np.arange(-half, half + .01, .02)
        self.box = self.box_place = np.array(
            [(x + a, y + b, z) for a in side for b in side for z in (.3, .4, .5)])

    def hide(self):
        self.box = np.zeros((0, 3))

    def clearance(self):
        """Smallest gap between the unpadded octagon and the box, in metres."""
        p = self.in_base(self.box_place)
        side = np.max([abs(p[:, 0]), abs(p[:, 1]),
                       (abs(p[:, 0]) + abs(p[:, 1]) - .304) / 2**.5 + .215], axis=0)
        return side.min() - .215

    def early(self):
        """An obstacle far ahead causes a new plan before the robot is close."""
        self.start_kinect()
        start, goal = (-2.1, 3.4, 0.), (.5, 3.4, 0.)
        self.place(start)
        self.plans.clear()
        self.diagnostics.clear()
        future = self.send([goal])
        self.moving()
        self.show(-.6, 3.4)
        gaps = []
        status, gap = self.finish(future, 40., lambda: len(self.plans) == 1 and
                                  gaps.append(self.clearance()))
        contacts = [d.route_contact_distance for d in self.diagnostics]
        first = next(c for c in contacts if c >= 0)
        print(f'early: status {status}, {len(self.plans)} plans, route contact seen {first:.2f} m '
              f'ahead, gap at the new plan {gaps[-1]:.2f} m, smallest gap {1000*gap:.0f} mm')
        assert status == GOOD and len(self.plans) == 2 and gap > 0
        assert first > .6 and gaps[-1] > .2

    def finish(self, future, timeout, during=lambda: None):
        """Wait for the goal. Return its status and the smallest gap to the box."""
        begin, gap = max(self.truth), 9.
        while not future.done():
            rclpy.spin_once(self.node, timeout_sec=.02)
            gap = min(gap, self.clearance())
            during()
            assert max(self.truth) - begin < timeout * 1e9, ('timeout', self.current())
        return future.result().status, gap

    def kinect(self):
        """Obstacles that only the Kinect sees."""
        self.start_kinect()
        start, goal = (-2.1, 3.4, 0.), (.5, 3.4, 0.)
        self.place(start)
        self.plans.clear()
        self.report('nothing there', self.send([goal]), goal)
        assert len(self.plans) == 1

        # It appears after planning, with room beside it.
        self.place(start)
        self.plans.clear()
        self.diagnostics.clear()
        future = self.send([goal])
        self.moving()
        self.show(-.6, 3.4)
        status, gap = self.finish(future, 40.)
        self.settle(.3)
        held = [d for d in self.diagnostics if d.state == 'Blocked']
        print(f'detour: status {status}, {len(self.plans)} plans, blocked {len(held)/25:.1f} s, '
              f'smallest gap {1000*gap:.0f} mm, goal {error(self.current(), goal)}', flush=True)
        assert status == GOOD and len(self.plans) == 2 and gap > 0
        assert error(self.current(), goal)[0] < 20

        # It covers the goal, so there is no way.
        self.hide()
        self.settle(9.)
        self.place(start)
        self.plans.clear()
        future = self.send([goal])
        self.moving()
        self.show(goal[0], goal[1])
        status, gap = self.finish(future, 40.)
        place = self.current()
        marked = [self.marked(n) for n in self.costmaps]
        self.settle(1.)
        print(f'no way: status {status}, {len(self.plans)} plans, smallest gap {1000*gap:.0f} mm, '
              f'marked {marked}', flush=True)
        assert status == GoalStatus.STATUS_ABORTED and len(self.plans) == 1 and gap > 0
        assert all(marked) and hypot(self.current()[0]-place[0], self.current()[1]-place[1]) < .01

    def kinect_close(self):
        """An obstacle on the goal that the Kinect loses from view as the robot gets close."""
        self.start_kinect()
        start, goal = (-2.1, 3.4, 0.), (.5, 3.4, 0.)
        for distance in (.75, .9, 1.05):
            self.hide()
            self.settle(6.)
            self.place(start)
            self.plans.clear()
            future = self.send([goal])
            self.wait(lambda: goal[0] - self.current()[0] < distance, 30.)
            self.show(goal[0], goal[1])
            status, gap = self.finish(future, 40.)
            print(f'{distance} m: status {status}, {len(self.plans)} plans, '
                  f'smallest gap {1000*gap:.0f} mm', flush=True)
            assert status == GoalStatus.STATUS_ABORTED and gap > 0

    def recovery(self):
        """Outdated obstacles do not end a goal, real ones do."""
        self.start_kinect()
        start, goal = (-1., 3.4, 0.), (.5, 3.4, 0.)
        self.place(start)
        self.show(goal[0], goal[1])
        self.settle(1.5)
        assert self.marked('global_costmap')
        self.plans.clear()
        status, _ = self.finish(self.send([goal]), 15.)
        print(f'real obstacle: status {status}, {len(self.plans)} plans', flush=True)
        assert status == GoalStatus.STATUS_ABORTED and not self.plans
        self.settle(1.)
        self.hide()
        assert self.marked('global_costmap')
        future = self.send([goal])
        self.wait(lambda: self.plans, 3.)
        delay = (max(self.truth) - self.seen) * 1e-9
        status = self.result(future, 30.).status
        print(f'outdated obstacle: planned {delay:.1f} s after it was last seen, status {status}')
        assert delay < 4. and status == GOOD  # Before voxel_decay.

    def decay(self):
        """Kinect obstacles are forgotten 5 s after they were last seen."""
        self.start_kinect()
        start, goal = (-2.1, 3.4, 0.), (.5, 3.4, 0.)
        for name in self.costmaps:
            self.hide()
            self.place((-.6, 3.4, 0.))
            self.show(.4, 3.4)
            self.settle(1.)
            self.hide()
            assert self.marked(name)
            self.wait(lambda: not self.marked(name), 15.)
            age = (max(self.truth) - self.seen) * 1e-9
            print(f'{name}: forgotten after {age:.1f} s', flush=True)
            assert 4.5 < age < 6.5

        # Gone and forgotten during the wait: drive on with the same plan.
        # The default route_blocked_timeout is too short to wait for that.
        client = self.node.create_client(SetParameters, 'tracking_controller/set_parameters')
        assert client.wait_for_service(5.)
        value = ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=10.)
        done = client.call_async(SetParameters.Request(parameters=[
            Parameter(name='FollowPath.route_blocked_timeout', value=value)]))
        self.wait(done.done)
        assert done.result().results[0].successful
        self.place(start)
        self.plans.clear()
        self.diagnostics.clear()
        future = self.send([goal])
        self.moving()
        self.set_paused(True)
        self.settle(.5)
        x = self.current()[0]
        self.show(x + .9, 3.4)
        self.settle(1.)
        self.hide()
        self.wait(lambda: max(self.truth) - self.seen > 2.5e9, 10.)
        self.set_paused(False)
        result = self.result(future, 30.)
        blocked = sum(d.state == 'Blocked' for d in self.diagnostics) / 25
        print(f'resume: status {result.status}, {len(self.plans)} plans, blocked {blocked:.1f} s')
        assert result.status == GOOD and len(self.plans) == 1 and blocked > .2

    def map_clearing(self):
        """The lidar removes outdated map obstacles, but never door edges."""
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.plans, grids = [], []
        self.node.create_subscription(Path, 'arips_controller/reference_path',
                                      self.plans.append, latched)
        self.node.create_subscription(OccupancyGrid, 'map', grids.append, latched)
        publisher = self.node.create_publisher(OccupancyGrid, 'map', latched)
        self.wait(lambda: grids and publisher.get_subscription_count() > 2)
        old = deepcopy(grids[0])
        data = np.array(old.data).reshape(old.info.height, old.info.width)
        # One box on the route and one behind a wall. Neither exists in Stage.
        places = (-.6, 3.4), (2., 3.)
        for x, y in places:
            i = int((x - old.info.origin.position.x) / old.info.resolution)
            j = int((y - old.info.origin.position.y) / old.info.resolution)
            data[j-2:j+3, i-2:i+3] = 100
        old.data = data.ravel().tolist()
        start, goal = (-2.1, 3.4, 0.), (.5, 3.4, 0.)

        def driven(label):
            trace = self.report(label, self.send([goal]), goal)
            return np.array([(m.pose.pose.position.x, m.pose.pose.position.y) for _, m in trace])
        # The planner prefers the middle of the corridor, so compare with a drive without the box.
        self.place(start)
        free = driven('no box')
        free = free[np.argsort(free[:, 0])]
        self.place(start)
        # Same rate as the periodic map updates of the localization.
        self.node.create_timer(1., lambda: publisher.publish(old))
        self.show(*places[1], .06)
        self.wait(lambda: self.marked('global_costmap', True))
        self.show(*places[0], .06)
        begin = max(self.truth)
        for name in self.costmaps:
            self.wait(lambda: not self.marked(name))
        print(f'cleared {(max(self.truth) - begin) * 1e-9:.1f} s after the hidden box appeared',
              flush=True)
        self.plans.clear()
        trace = driven('outdated box')
        aside = np.abs(trace[:, 1] - np.interp(trace[:, 0], *free.T)).max()
        self.show(*places[1], .06)
        hidden = self.marked('global_costmap', True)
        print(f'largest sidestep {1000*aside:.0f} mm, {len(self.plans)} plans, '
              f'hidden box kept: {hidden}', flush=True)
        assert aside < .02 and len(self.plans) == 1 and hidden

        # The lidar sees through this door edge all the time.
        self.place(start)
        doors = self.node.create_publisher(SemanticMap, '/semantic_map', latched)
        msg, door = SemanticMap(), Door()
        msg.header.frame_id = 'map'
        door.pivot.x = door.extent.x = -.98  # Not on a cell boundary.
        door.pivot.y, door.extent.y = 3., 3.8
        msg.doors = [door]
        doors.publish(msg)
        self.box_place = np.array([(-.98, y, 0.) for y in np.arange(3.03, 3.78, .01)])
        for name in self.costmaps:
            self.wait(lambda: self.marked(name, True))
        self.settle(3.)
        assert all(self.marked(name, True) for name in self.costmaps)
        self.diagnostics.clear()
        status, gap = self.finish(self.send([goal]), 40.)
        # The teleport between the goals must not count as a localization shift.
        first = next(d for d in self.diagnostics if d.state in ('Tracking', 'Turning'))
        assert hypot(first.correction_x, first.correction_y) < .001, first
        kept = self.marked('global_costmap', True)
        print(f'door edge: status {status}, smallest gap {1000*gap:.0f} mm, kept: {kept}')
        assert status == GOOD and gap > 0 and kept

    def booth_drive(self, label, start, goal, walls, shifts=None, early=None):
        """Drive with a wrong pose estimate that changes about once per second.

        shifts() returns the next (x, y, yaw) error of the estimate, early is an
        error that is already there when planning starts.
        """
        def estimate_error(e):
            nonlocal wrong
            wrong = e
            self.pose_error.publish(Vector3(x=e[0], y=e[1], z=e[2]))

        wrong = (0., 0., 0.)
        estimate_error(wrong)
        self.place(start)
        if early:
            estimate_error(early)
            self.settle(.4)
        plans = []
        plan_sub = self.node.create_subscription(Path, 'plan', plans.append, 10)
        self.diagnostics.clear()
        begin = max(self.truth)
        due = begin + 5e8
        future = self.send([goal])
        while not future.done() and max(self.truth) - begin < 90e9:
            if shifts and max(self.truth) >= due:
                estimate_error(shifts())
                due = max(self.truth) + 1e9
            rclpy.spin_once(self.node, timeout_sec=.02)
        done = future.done()
        if not done:
            self.result(self.handle.cancel_goal_async())
        self.settle(.3)
        x, y, yaw = self.current()
        mm, deg = error((x + wrong[0], y + wrong[1], yaw + wrong[2]), goal)
        trace = [pose(m.pose.pose) for t, m in sorted(self.truth.items()) if t >= begin][::5]
        gap = min(map(walls.clearance, trace))
        good = done and future.result().status == GOOD
        reasons = sorted({d.stop_reason for d in self.diagnostics if d.stop_reason})
        print(f'{"ok  " if good else "FAIL"} {label}: {(max(self.truth)-begin)*1e-9:.1f} s, '
              f'goal {mm:.0f} mm {deg:.1f} deg, clearance {1000*gap:.0f} mm, '
              f'{len(plans)} plans, stops {reasons}, '
              f'{"" if good else (self.current(), future.result().result.error_msg if done else "timeout")}',
              flush=True)
        self.node.destroy_subscription(plan_sub)
        estimate_error((0., 0., 0.))
        return good, gap

    def booth(self, args, jumps=None):
        """Drive out of the booth, back in nose first, out, and in backwards."""
        self.pose_error = self.node.create_publisher(Vector3, 'localization_error', 10)
        self.wait(lambda: self.pose_error.get_subscription_count() > 0)
        walls = Walls(args.world)
        out = (OFFICE[0], OFFICE[1], 0.)
        drives = {'out': (BOOTH, out), 'out y=.03': ((0., .03, 0.), out),
                  'in': (OFFICE, BOOTH), 'in backwards': (OFFICE, BACKED_IN)}
        results = []
        for seed in range(args.seed, args.seed + args.runs):
            for name, (start, goal) in drives.items():
                rng, shifts, early = Random(f'{seed} {name}'), None, None
                if jumps:
                    low, high, turn = jumps

                    def shifts(rng=rng):
                        size, course = rng.uniform(low, high), rng.uniform(-pi, pi)
                        return size*cos(course), size*sin(course), rng.uniform(-turn, turn)

                    early = shifts() if seed % 2 else None
                results.append(self.booth_drive(
                    f'{name} #{seed}', start, goal, walls, shifts, early))
        good = sum(g for g, _ in results)
        gap = min(c for _, c in results)
        print(f'{good}/{len(results)} drives succeeded, smallest clearance {1000*gap:.0f} mm')
        assert gap > -.012, 'pushed into a wall'
        assert good == len(results)

    def booth_obstacle(self, args):
        """Something stands in the booth mouth. Stop before it, go on once it is gone."""
        self.pose_error = self.node.create_publisher(Vector3, 'localization_error', 10)
        self.wait(lambda: self.pose_error.get_subscription_count() > 0)
        # A flat board across the way, as (x, y) in the true world.
        board = np.array([(-.45, y) for y in np.arange(-.12, .22, .01)])
        front = .094
        for wrong in ((0., 0., 0.), (.03, 0., 0.), (-.03, 0., 0.), (0., .03, 0.)):
            self.pose_error.publish(Vector3())
            self.place(OFFICE)
            self.pose_error.publish(Vector3(x=wrong[0], y=wrong[1], z=wrong[2]))
            self.settle(.4)
            future, gaps = self.send([BOOTH]), []
            begin = max(self.truth)
            while not future.done() and max(self.truth) - begin < 12e9:
                x, y, yaw = self.current()
                dx, dy = board[:, 0] - x, board[:, 1] - y
                ahead, side = cos(yaw)*dx + sin(yaw)*dy, cos(yaw)*dy - sin(yaw)*dx
                gaps.append(float(ahead[abs(side) < .21].min(initial=9.)) - front)
                # The laser looks backwards and sits .116 m behind the wheels.
                angles = np.arctan2(side, ahead + .116)
                scan = LaserScan(angle_min=pi-.4, angle_max=pi+.4, angle_increment=.01,
                                 range_min=.01, range_max=12., ranges=[float('nan')]*81)
                for a, r in zip(angles, np.hypot(side, ahead + .116)):
                    if abs(a) < .4:
                        scan.ranges[round((a + .4) / .01)] = float(r)
                scan.header.frame_id = 'laser'
                scan.header.stamp = self.truth[max(self.truth)].header.stamp
                self.scan.publish(scan)
                self.settle(.02)
            stopped = min(gaps)
            blocked = not future.done() or future.result().status != GOOD
            if not future.done():
                self.result(self.handle.cancel_goal_async())
            self.settle(1.)
            result = self.result(self.send([BOOTH]), 60.)
            print(f'obstacle, estimate off by {wrong[:2]}: smallest gap {1000*stopped:.0f} mm, '
                  f'then status {result.status}', flush=True)
            assert blocked and stopped > 0, 'obstacle ignored'
            assert result.status == GOOD
        self.pose_error.publish(Vector3())

    def load(self):
        """Compare CPU time with and without a dense Kinect cloud."""
        names = ('planner_server', 'tracking_contr')
        space = os.readlink('/proc/self/ns/net')
        pids = {}
        for p in File('/proc').glob('[0-9]*'):
            try:
                name = (p / 'comm').read_text().strip()
                if name.startswith(names) and os.readlink(p / 'ns/net') == space:
                    pids[name] = p
            except OSError:
                pass
        assert len(pids) == 2, pids

        def cpu():
            fields = {n: (p / 'stat').read_text().rsplit(')', 1)[1].split()
                      for n, p in pids.items()}
            return {n: (int(f[11]) + int(f[12])) / os.sysconf('SC_CLK_TCK')
                    for n, f in fields.items()}

        def drive(label):
            for _ in range(2):
                self.place(ROUTES[0][0])
                before, begin = cpu(), max(self.truth)
                self.report(label, self.send([ROUTES[0][1]]), ROUTES[0][1])
                span = (max(self.truth) - begin) * 1e-9
                print('  CPU % of one core:', {n: round(100*(v - before[n])/span, 1)
                                               for n, v in cpu().items()}, flush=True)

        drive('without cloud')
        self.start_kinect(15.)
        # Surfaces beside the route: many points, but nothing in the way.
        self.box = self.box_place = np.array(
            [(x, y, z) for x in np.arange(-2., 2., .03) for y in (2.3, 4.5)
             for z in np.arange(.3, 1.5, .03)])
        points = len(self.box)
        drive(f'with cloud ({points} points before the camera cone)')


PARTS = {
    'routes1': lambda c: c.routes([0, 1, 2]),
    'routes2': lambda c: c.routes([3, 4]),
    'shapes': TrackingCheck.shapes,
    'jumps': TrackingCheck.jumps,
    'controls': TrackingCheck.controls,
    'obstacle': TrackingCheck.obstacle,
    'early': TrackingCheck.early,
    'kinect': TrackingCheck.kinect,
    'kinect_close': TrackingCheck.kinect_close,
    'recovery': TrackingCheck.recovery,
    'decay': TrackingCheck.decay,
    'map_clearing': TrackingCheck.map_clearing,
    'load': TrackingCheck.load,
}
# Need tracking.launch.py world:=lu or world:=lu_gazebo and the same --world.
BOOTH_PARTS = {
    'booth': lambda c, a: c.booth(a),
    'booth_jumps': lambda c, a: c.booth(a, (.01, .03, pi/180)),
    'booth_obstacle': lambda c, a: c.booth_obstacle(a),
    'booth_hard': lambda c, a: c.booth(a, (.04, .04, pi/60)),
}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('part', choices=[*PARTS, *BOOTH_PARTS])
    parser.add_argument('--world', choices=WALLS, default='lu', help='only for the booth parts')
    parser.add_argument('--seed', type=int, default=0, help='first run of the booth parts')
    parser.add_argument('--runs', type=int, default=5, help='runs of the booth parts')
    args = parser.parse_args()
    rclpy.init(args=[])
    try:
        check = TrackingCheck(rclpy.create_node('check_tracking'))
        try:
            if args.part in PARTS:
                PARTS[args.part](check)
            else:
                BOOTH_PARTS[args.part](check, args)
            print(args.part, 'passed')
        finally:
            check.shutdown()
    except KeyboardInterrupt:
        pass
