"""Integration check for a fresh, isolated headless map_tuning simulation."""
import math
import time

from arips_base_msgs.msg import GeoSegment, GeoSegmentProgress
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
import rclpy


def arc(i, v=0., w=0., ms=1000, parent=-1, fraction=1.):
    msg = GeoSegment(id=i, linear=v, rot=w, after_id=parent,
                     after_completion_fraction=fraction)
    msg.duration.sec, msg.duration.nanosec = divmod(ms * 1000000, 1000000000)
    return msg


def integrate(pose, msg, fraction=1.):
    x, y, yaw = pose
    duration = fraction * (msg.duration.sec + msg.duration.nanosec * 1e-9)
    half = msg.rot * duration / 2
    chord = msg.linear * duration * (math.sin(half)/half if half else 1)
    return x + chord*math.cos(yaw+half), y + chord*math.sin(yaw+half), yaw + 2*half


def check(label, actual, expected):
    dx, dy, da = (x-y for x, y in zip(actual, expected))
    mm = 1000*math.hypot(dx, dy)
    deg = abs(math.degrees(math.remainder(da, 2*math.pi)))
    print(f'{label}: {mm:.4f} mm, {deg:.5f} deg')
    assert mm <= 1 and deg <= .1, (actual, expected)


class Check:
    def __init__(self, node):
        self.node = node
        self.pose = self.progress = None
        self.seen = set()
        self.still = False
        self.stamps = set()
        self.moving = {}
        self.gseg = node.create_publisher(GeoSegment, '/gseg', 100)
        self.cmd = node.create_publisher(TwistStamped, '/cmd_vel', 10)
        node.create_subscription(Odometry, '/ground_truth', self.truth, 50)
        node.create_subscription(GeoSegmentProgress, '/gseg_progress', self.update, 50)
        node.create_subscription(Odometry, '/odom', self.odom, 50)

    def truth(self, msg):
        p = msg.pose.pose
        self.pose = (p.position.x, p.position.y,
                     2*math.atan2(p.orientation.z, p.orientation.w))
        v = msg.twist.twist
        self.still = math.hypot(v.linear.x, v.linear.y) < 1e-7 and abs(v.angular.z) < 1e-7
        self.moving[msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec] = (
            math.hypot(v.linear.x, v.linear.y))

    def odom(self, msg):
        self.stamps.add(msg.header.stamp.nanosec + msg.header.stamp.sec*10**9)

    def update(self, msg):
        self.progress = msg
        self.seen.add(msg.id)
        assert 0 <= msg.progress_fraction <= 1

    def wait(self, condition, timeout=5.):
        end = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > end:
                raise TimeoutError((self.pose, self.progress, self.seen))
            rclpy.spin_once(self.node, timeout_sec=.02)

    def wait_id(self, i, fraction=0.):
        self.wait(lambda: self.progress.id == i and self.progress.progress_fraction >= fraction)

    def idle(self):
        self.wait(lambda: self.still and self.progress.id == -1)
        assert self.progress.progress_fraction == 1
        assert self.progress.remaining_duration.sec == self.progress.remaining_duration.nanosec == 0

    def send(self, *commands):
        for command in commands:
            self.gseg.publish(command)

    def run(self):
        self.wait(lambda: self.pose and self.progress and self.stamps and
                  self.gseg.get_subscription_count() == self.cmd.get_subscription_count() == 1
                  and self.node.count_subscribers('/stage/gseg_raw') == 1, 15)
        self.idle()
        start = self.pose
        a = arc(1, .16, .4)
        b = arc(2, .15, -.5, 800, 1)
        sent = time.monotonic()
        self.send(a, b)
        self.wait_id(1)
        assert time.monotonic() - sent >= .045
        self.wait_id(2)
        stamp = self.progress.header.stamp
        self.wait(lambda: stamp.nanosec + stamp.sec*10**9 in self.stamps)
        self.idle()
        check('full arcs', self.pose, integrate(integrate(start, a), b))

        # Both wheels can change speed within the 10 mm/s junction allowance.
        # Check ground-truth speed on the first frame of the replacement.
        start = self.pose
        first = arc(10, .16, .4)
        follow = arc(11, .16, .45, 500, 10, .65)
        self.send(first, arc(12, -.1, parent=10))
        self.wait_id(10, .2)
        assert self.progress.progress_fraction < .5
        self.send(follow)
        self.wait_id(11)
        stamp = self.progress.header.stamp
        key = stamp.sec*10**9 + stamp.nanosec
        self.wait(lambda: key in self.moving)
        assert self.moving[key] > .15
        self.idle()
        assert 12 not in self.seen
        check('moving cut at 65%', self.pose, integrate(integrate(start, first, .65), follow))

        # A long turn exposes first-order (start-heading) integration errors.
        start = self.pose
        fast = arc(15, .34, 1.1)
        self.send(fast)
        self.wait_id(15)
        self.idle()
        check('fast arc', self.pose, integrate(start, fast))

        for stop in (False, True):
            start = self.pose
            self.seen.clear()
            self.send(a, b)
            self.wait_id(1, .2)
            assert self.progress.progress_fraction < .5
            new = arc(3, -.12, -.3, 0 if stop else 800, 1, .7)
            self.send(new)
            if not stop:
                self.wait_id(3)
            self.idle()
            assert 2 not in self.seen
            check('scheduled stop' if stop else 'cut at 70%', self.pose,
                  integrate(integrate(start, a, .7), new))

        start = self.pose
        spin = arc(5, 0., -1.6, 400, 4)
        self.send(arc(4, ms=200), arc(5, .2, parent=4),
                  arc(6, .1), spin, arc(7, .1, ms=1001))
        self.wait_id(5)
        self.idle()
        check('replace, dwell and bounded rotation', self.pose, integrate(start, spin))
        assert not {6, 7} & self.seen

        for bad in (arc(9, parent=1, fraction=.1), arc(9, parent=999), a, arc(-1, ms=0)):
            self.send(a, b)
            self.wait_id(1, .3)
            self.send(bad)
            self.wait(lambda: self.progress.id == -1 and self.still, .45)
        print('late, missing, duplicate active and immediate stop passed')

        self.send(arc(8, ms=900), a)
        self.wait_id(8)
        cmd = TwistStamped()
        cmd.twist.linear.x = -.1
        self.cmd.publish(cmd)
        self.wait(lambda: self.progress.id == -1 and not self.still, .4)
        self.cmd.publish(TwistStamped())
        self.idle()
        print('cmd_vel takeover passed')

        self.seen.clear()
        self.send(*(arc(i, ms=600 if i == 100 else 60) for i in range(100, 150)))
        self.wait_id(100)
        self.send(arc(150, ms=200))
        self.idle()
        assert self.seen == {-1, *range(100, 150)}, self.seen
        print('50-slot burst and overflow passed')

        # Outlast Stage's five-second velocity watchdog. Each command
        # contributes to the final angle and must be observed in order.
        start = self.pose
        commands = [arc(i, 0., .3, 120, i-1 if i != 200 else -1)
                    for i in range(200, 250)]
        self.send(*commands)
        for msg in commands:
            self.wait_id(msg.id)
            start = integrate(start, msg)
        self.idle()
        check('50 linked spins past the watchdog timeout', self.pose, start)


def main():
    with rclpy.init():
        check_node = Check(rclpy.create_node('check_stage_segments'))
        try:
            check_node.run()
        except KeyboardInterrupt:
            pass
        finally:
            if check_node.progress is not None and rclpy.ok():
                check_node.send(arc(-1, ms=0))


if __name__ == '__main__':
    main()
