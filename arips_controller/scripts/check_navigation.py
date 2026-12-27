"""Drive a fresh, isolated Stage world through the real Nav2 actions."""
from math import atan2, cos, degrees, dist, hypot, pi, remainder, sin, sqrt
from time import monotonic

from action_msgs.msg import GoalStatus
from arips_base_msgs.msg import GeoSegment, GeoSegmentProgress
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav2_msgs.action import FollowPath, NavigateToPose
from nav2_msgs.srv import ManageLifecycleNodes
from nav_msgs.msg import Odometry, Path
import rclpy
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, UInt32
from std_srvs.srv import SetBool
from visualization_msgs.msg import Marker, MarkerArray


def pose(p):
    return p.position.x, p.position.y, 2 * atan2(p.orientation.z, p.orientation.w)


def stamped(x, y, yaw):
    p = PoseStamped()
    p.header.frame_id = 'map'
    p.pose.position.x, p.pose.position.y = float(x), float(y)
    p.pose.orientation.z, p.pose.orientation.w = sin(yaw / 2), cos(yaw / 2)
    return p


def advance(p, cmd, fraction):
    x, y, yaw = p
    dt = (cmd.duration.sec + cmd.duration.nanosec * 1e-9) * fraction
    half = cmd.rot * dt / 2
    chord = cmd.linear * dt * (sin(half) / half if half else 1)
    return x + chord * cos(yaw + half), y + chord * sin(yaw + half), yaw + 2 * half


def error(a, b):
    return 1000 * dist(a[:2], b[:2]), abs(degrees(remainder(a[2] - b[2], 2*pi)))


def stamp(msg):
    return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec


def path_errors(path, trace, spacing=.01):
    # Project in path order. Only advance to the next edge when it is closer.
    edges = [(a, b) for a, b in zip(path, path[1:]) if dist(a[:2], b[:2]) > 1e-5]
    if not edges:
        return [1000 * dist(path[0][:2], p[:2]) for p in trace]
    index = 0
    values = []
    carry = 0.
    for a, b in zip(trace, trace[1:]):
        length = dist(a[:2], b[:2])
        carry += length
        while carry >= spacing:
            carry -= spacing
            x, y = [end + (start - end) * carry / length for start, end in zip(a[:2], b[:2])]

            def lateral(i):
                u, v = edges[i]
                dx, dy = v[0]-u[0], v[1]-u[1]
                t = max(0., min(1., ((x-u[0])*dx + (y-u[1])*dy) / (dx*dx + dy*dy)))
                return 1000 * hypot(x-u[0]-dx*t, y-u[1]-dy*t)

            while index+1 < len(edges) and lateral(index+1) <= lateral(index):
                index += 1
            values.append(lateral(index))
    return sorted(values or [0.])


class Check:
    def __init__(self, node):
        self.node = node
        self.nav = ActionClient(node, NavigateToPose, 'navigate_to_pose')
        self.follow = ActionClient(node, FollowPath, 'follow_path')
        self.pause = node.create_client(SetBool, 'arips_controller/set_paused')
        self.step = node.create_publisher(UInt32, 'arips_controller/step', 10)
        self.twist = node.create_publisher(TwistStamped, 'cmd_vel', 10)
        self.scan = node.create_publisher(LaserScan, 'dscan', 10)
        self.plan_goal = node.create_publisher(PoseStamped, 'plan_goal', 1)
        self.preview = []
        node.create_subscription(MarkerArray, 'arips_controller/arc_preview',
                                 self.read_markers, 5)
        self.truth, self.progress, self.odom, self.sent = {}, {}, {}, []
        self.paused = self.path = None
        for topic, data, kind in [('ground_truth', self.truth, Odometry),
                                  ('odom', self.odom, Odometry),
                                  ('gseg_progress', self.progress, GeoSegmentProgress)]:
            node.create_subscription(kind, topic, lambda m, d=data: d.update({stamp(m): m}), 100)
        node.create_subscription(GeoSegment, 'gseg', self.sent.append, 100)
        node.create_subscription(Path, 'plan', lambda m: setattr(self, 'path', m), 10)
        node.create_subscription(Bool, 'arips_controller/paused',
                                 lambda m: setattr(self, 'paused', m.data),
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.wait(lambda: self.truth and self.progress and self.odom and self.paused is False
                  and self.nav.server_is_ready() and self.follow.server_is_ready()
                  and node.count_subscribers('/stage/gseg_raw') == 1, 45)
        self.settle(1.)
        t = max(self.truth.keys() & self.odom.keys())
        self.origin = pose(self.truth[t].pose.pose), pose(self.odom[t].pose.pose)

    def read_markers(self, msg):
        self.preview = [m for m in msg.markers if m.action == Marker.ADD]

    def preview_labels(self):
        return [m.text for m in self.preview if m.ns == 'segment_ids']

    def check_preview(self):
        self.wait(lambda: self.plan_goal.get_subscription_count() > 0)
        self.plan_goal.publish(stamped(-1.5, 3.4, 0.))
        self.wait(lambda: len(self.preview_labels()) == 15)
        assert not self.sent
        traces = {m.ns: m.points for m in self.preview if m.ns in ('reference', 'fitted')}
        for name in ('reference', 'fitted'):
            end = traces[name][-1]
            assert hypot(end.x + 1.5, end.y - 3.4) < 1e-5
        assert self.preview_labels() == [f'~{i}' for i in range(1, 16)]
        dots = [m for m in self.preview if m.ns == 'boundaries']
        lines = [m for m in self.preview if m.ns == 'arcs']
        assert len(dots) == len(lines) == 15
        for line, dot in zip(lines, dots):
            assert line.points[-1] == dot.pose.position
            assert line.color.r > .9 and .3 < line.color.g < .6
        print('planning-only arc preview passed')

    def drift(self):
        t = max(self.truth.keys() & self.odom.keys())
        a, b = self.origin
        x, y, yaw = pose(self.odom[t].pose.pose)
        theta = a[2] - b[2]
        aligned = (a[0] + (x-b[0])*cos(theta) - (y-b[1])*sin(theta),
                   a[1] + (x-b[0])*sin(theta) + (y-b[1])*cos(theta), yaw+theta)
        return error(aligned, pose(self.truth[t].pose.pose))

    def wait(self, ready, timeout=10.):
        end = monotonic() + timeout
        while not ready():
            if monotonic() > end:
                raise TimeoutError((self.current() if self.truth else None, len(self.sent), self.paused))
            rclpy.spin_once(self.node, timeout_sec=.03)

    def settle(self, seconds):
        end = max(self.truth) + seconds * 1e9
        self.wait(lambda: max(self.truth) >= end)

    def current(self):
        return pose(self.truth[max(self.truth)].pose.pose)

    def result(self, future, timeout=10.):
        self.wait(future.done, timeout)
        return future.result()

    def send(self, path):
        if len(path) == 1:
            self.path = None
            request = self.nav.send_goal_async(NavigateToPose.Goal(pose=stamped(*path[-1])))
        else:
            self.path = Path(poses=[stamped(*p) for p in path])
            self.path.header.frame_id = 'map'
            request = self.follow.send_goal_async(FollowPath.Goal(
                path=self.path, controller_id='FollowPath', goal_checker_id='general_goal_checker'))
        handle = self.result(request)
        assert handle.accepted
        self.handle = handle
        return handle.get_result_async()

    def drive(self, label, path, continuous=False):
        start = self.current()
        t0 = max(self.truth)
        offset = len(self.sent)
        result = self.result(self.send(path), 35.)
        assert result.status == GoalStatus.STATUS_SUCCEEDED, (label, result, self.current())
        reached = self.current()
        self.settle(.25)
        assert self.progress[max(self.progress)].id == -1
        assert dist(reached[:2], self.current()[:2]) < .0001
        assert self.path
        commands = self.sent[offset:]
        reference = [pose(p.pose) for p in self.path.poses]
        planned = [start]
        for cmd in commands:
            base = planned[-1]
            planned.extend(advance(base, cmd, i/10) for i in range(1, 11))
        plan_mm, plan_deg = error(planned[-1], path[-1])
        deviation = max(path_errors(reference, planned, .001))
        pivots = sum(m.linear == 0 and m.rot != 0 for m in commands)
        print(f'  serialized path max {deviation:.3f} mm, endpoint {plan_mm:.3f} mm '
              f'{plan_deg:.4f} deg, {pivots} pivot commands')
        assert deviation <= 10
        if continuous:
            assert not pivots
            assert plan_mm <= .1 and plan_deg <= .01
        expected, last = start, None
        trace, errors = [], []
        ids = set()
        for t in sorted(self.truth.keys() & self.progress.keys() & self.odom.keys()):
            if t <= t0:
                continue
            actual = pose(self.truth[t].pose.pose)
            trace.append(actual)
            progress = self.progress[t]
            if progress.id < 0:
                continue
            ids.add(progress.id)
            while last is None or last.id != progress.id:
                if last is not None:
                    expected = advance(expected, last, 1.)
                assert commands, (label, progress.id, ids)
                last = commands.pop(0)
            errors.append(error(advance(expected, last, progress.progress_fraction), actual))
        assert errors and not commands, (label, commands)
        arc_mm, arc_deg = map(max, zip(*errors))
        goal_mm, goal_deg = error(self.current(), path[-1])
        values = path_errors([pose(p.pose) for p in self.path.poses], trace)
        rms = sqrt(sum(x*x for x in values)/len(values))
        p95 = values[int(.95*(len(values)-1))]
        print(f'{label} ({len(ids)} arcs) max arc {arc_mm:.3f} mm {arc_deg:.4f} deg, '
              f'path RMS/p95/max {rms:.2f}/{p95:.2f}/{max(values):.2f} mm, '
              f'goal {goal_mm:.3f} mm {goal_deg:.4f} deg')
        print('  cumulative odom drift %.3f mm %.4f deg' % self.drift())
        assert arc_mm <= 1 and arc_deg <= .1
        assert p95 <= 10 and max(values) <= 25
        assert goal_mm <= 5 and goal_deg <= .5

    def set_paused(self, value):
        reply = self.result(self.pause.call_async(SetBool.Request(data=value)))
        assert reply.success
        self.wait(lambda: self.paused == value)

    def cancel(self):
        x, y, yaw = self.current()
        future = self.send([(x, y, yaw), (x-.2*cos(yaw), y-.2*sin(yaw), yaw)])
        self.wait(lambda: self.progress[max(self.progress)].id >= 0)
        self.settle(.2)
        assert self.result(self.handle.cancel_goal_async()).goals_canceling
        assert self.result(future).status == GoalStatus.STATUS_CANCELED
        self.settle(.4)
        assert self.progress[max(self.progress)].id < 0
        assert self.sent[-1].id < 0 and self.sent[-1].after_id < 0
        print('cancel and brake passed')

    def obstacle(self, jump=None):
        # A short burst on the simulated lidar topic adds a virtual return
        # inside the queued sweep just beyond the current footprint.
        x, y, yaw = self.current()
        goal = (x+.42*cos(yaw), y+.42*sin(yaw), yaw)
        future = self.send([(x, y, yaw), goal])
        self.wait(lambda: self.progress[max(self.progress)].id >= 0)
        self.settle(.25)
        if jump:
            jump()
        before = len(self.sent)
        scan = LaserScan(angle_min=pi-.05, angle_max=pi+.05, angle_increment=.01,
                         range_min=.01, range_max=12., ranges=[.28]*11)
        # Use the actual simulated laser frame, 116 mm behind the wheel center.
        scan.header.frame_id = 'laser'
        for _ in range(20):
            scan.header.stamp = self.truth[max(self.truth)].header.stamp
            self.scan.publish(scan)
            self.settle(.02)
            if any(not (m.duration.sec or m.duration.nanosec) for m in self.sent[before:]):
                break
        else:
            raise AssertionError('no stop for obstacle in queue')
        assert self.result(future, 15.).status == GoalStatus.STATUS_SUCCEEDED
        print('queued obstacle stop and automatic restart passed')

    def scheduled_pause(self):
        # The short triangular profile leaves room for a cut after transit.
        x, y, yaw = self.current()
        goal = (x+.055*cos(yaw), y+.055*sin(yaw), yaw)
        future = self.send([(x, y, yaw), goal])
        self.wait(lambda: self.progress[max(self.progress)].id >= 0)
        self.settle(.28)
        start = len(self.sent)
        self.set_paused(True)
        self.settle(.1)
        stop = self.sent[-1]
        assert len(self.sent) > start and stop.after_id >= 0 and stop.id < 0
        assert not future.done()
        self.set_paused(False)
        assert self.result(future).status == GoalStatus.STATUS_SUCCEEDED
        self.settle(.25)
        mm, deg = error(self.current(), goal)
        assert mm <= 5 and deg <= .5
        print(f'scheduled pause at {stop.after_id}/{stop.after_completion_fraction:.3f} passed')

    def controls(self):
        x, y, yaw = self.current()
        destination = (x+.5*cos(yaw), y+.5*sin(yaw), yaw)
        future = self.send([(x, y, yaw), destination])
        self.wait(lambda: self.progress[max(self.progress)].id >= 0)
        self.settle(.25)
        lines = [m for m in self.preview if m.ns == 'arcs']
        labels = self.preview_labels()
        assert lines[0].color.g > .9 and lines[1].color.b > .9 and lines[-1].color.r > .9
        assert int(labels[0]) == self.progress[stamp(lines[0])].id
        assert labels[1].isdigit() and labels[-1].startswith('~')
        self.set_paused(True)
        self.settle(.15)
        assert not future.done()
        self.twist.publish(TwistStamped())
        self.settle(.2)
        assert not future.done()
        start = max(self.progress)
        labels = self.preview_labels()
        assert len(labels) >= 3 and all(label.startswith('~') for label in labels)
        expected = {int(label[1:]) for label in labels[:3]}
        self.step.publish(UInt32(data=3))
        self.wait(lambda: not self.paused)
        self.wait(lambda: self.paused)
        self.settle(.2)
        ids = {m.id for t, m in self.progress.items() if t > start and m.id >= 0}
        assert ids == expected and not future.done(), ids
        print('pause, paused cmd_vel, three steps passed', sorted(ids))
        self.set_paused(False)
        self.wait(lambda: self.progress[max(self.progress)].id >= 0)
        self.twist.publish(TwistStamped())
        assert self.result(future).status == GoalStatus.STATUS_ABORTED
        self.settle(.4)
        assert self.progress[max(self.progress)].id < 0
        assert not self.preview
        print('resume and cmd_vel takeover passed')

    def replace(self):
        x, y, yaw = self.current()
        old = self.send([(x, y, yaw), (x+.48, y, 0.)])
        self.wait(lambda: self.progress[max(self.progress)].id >= 0)
        self.settle(.35)
        goal = (x+.37, y+.025, .10)
        before = len(self.sent)
        new = self.send([self.current(), goal])
        assert self.result(old).status == GoalStatus.STATUS_ABORTED
        assert self.result(new).status == GoalStatus.STATUS_SUCCEEDED
        self.settle(.25)
        assert self.sent[before].after_id >= 0
        mm, deg = error(self.current(), goal)
        print(f'moving replan goal {mm:.3f} mm {deg:.4f} deg')
        assert mm <= 5 and deg <= .5

    def shutdown(self):
        manager = self.node.create_client(ManageLifecycleNodes,
                                          'lifecycle_manager_navigation/manage_nodes')
        if manager.wait_for_service(timeout_sec=2.):
            assert self.result(manager.call_async(ManageLifecycleNodes.Request(
                command=ManageLifecycleNodes.Request.SHUTDOWN))).success

    def run(self):
        self.check_preview()
        self.drive('NavigateToPose', [(-1.743, 3.40, 0.)])
        x, y, yaw = self.current()
        self.drive('reverse', [(x, y, yaw), (x-.32, y, 0.)])
        x, y, yaw = self.current()
        # Straight reference with a co-located 90 degree end rotation.
        corner = (x+.18, y, pi/2)
        self.drive('perpendicular arrival', [(x, y, yaw), (x+.18, y, 0.), corner], True)
        self.drive('reverse departure', [self.current(), (*self.current()[:2], 0.), (x, y, 0.)], True)
        x, y, yaw = self.current()
        # Two opposite arcs of radius 100 mm reverse the inner wheel.
        bend = [(x, y, yaw)]
        for sign in (1, -1):
            a, b, h = bend[-1]
            for i in range(1, 13):
                t = h + sign*i*.05
                bend.append((a+sign*.1*(sin(t)-sin(h)), b+sign*.1*(cos(h)-cos(t)), t))
        self.drive('tight S', bend, True)
        self.drive('reverse tight S', list(reversed(bend)), True)
        x, y, yaw = self.current()
        self.drive('pivot', [(x, y, yaw), (x, y, .45)])
        self.drive('turn back', [(*self.current()[:2], .45), (x, y, 0.)])
        # Crossing the final pose on the outbound leg must not finish the goal.
        x, y, yaw = self.current()
        outbound = max(self.truth)
        self.drive('out and back', [(x, y, yaw), (x+.19, y, 0.), (x+.05, y, 0.)])
        assert max(m.pose.pose.position.x for m in self.truth.values()
                   if stamp(m) >= outbound) >= x+.185
        self.drive("Nav2 corner", [(x+.285, y+.135, .50)])
        self.drive("return heading", [self.current(), (*self.current()[:2], 0.)])
        self.replace()
        x, y, yaw = self.current()
        self.drive('curve', [(x+.5*(sin(yaw+i*.025)-sin(yaw)),
                              y+.5*(cos(yaw)-cos(yaw+i*.025)), yaw+i*.025)
                             for i in range(21)])
        self.scheduled_pause()
        self.controls()
        self.obstacle()
        self.cancel()


if __name__ == '__main__':
    rclpy.init()
    try:
        check = Check(rclpy.create_node('check_segment_navigation'))
        try:
            check.run()
        finally:
            check.shutdown()
    except KeyboardInterrupt:
        pass
