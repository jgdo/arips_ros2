"""Regression for a fresh isolated stage_segments launch with localization jumps enabled."""
import argparse
from math import atan2, cos, dist, hypot, pi, remainder, sin
from random import Random

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Vector3, Vector3Stamped
import rclpy
from tf2_msgs.msg import TFMessage

from check_navigation import Check, error, path_errors, pose, stamp


def bend(start):
    """Two tangent arcs in the initial open corridor."""
    path = [start]
    for sign in (-1, 1):
        x, y, h = path[-1]
        for i in range(1, 13):
            yaw = h + sign * i * .02
            path.append((x + sign * (sin(yaw) - sin(h)),
                         y + sign * (cos(h) - cos(yaw)), yaw))
    return path


class JumpCheck(Check):
    def __init__(self, node):
        super().__init__(node)
        self.applied = []
        self.transforms = {}
        node.create_subscription(TFMessage, '/tf', self.read_tf, 100)
        self.jump = node.create_publisher(Vector3, '/localization_jump', 10)
        node.create_subscription(Vector3Stamped, '/localization_jump_applied',
                                 self.applied.append, 10)
        self.wait(lambda: self.jump.get_subscription_count() and
                  node.count_publishers('/localization_jump_applied'))

    def read_tf(self, msg):
        for tf in msg.transforms:
            if tf.header.frame_id == 'map' and tf.child_frame_id == 'odom':
                self.transforms[stamp(tf)] = tf.transform

    def shift(self, dx, dy):
        n = len(self.applied)
        self.jump.publish(Vector3(x=dx, y=dy))
        self.wait(lambda: len(self.applied) > n)
        event = self.applied[n]
        t = stamp(event)
        print(f'  applied at {t} ns: {dx:.9f} {dy:.9f} m', flush=True)
        assert dist((dx, dy), (event.vector.x, event.vector.y)) < 1e-8
        self.wait(lambda: t in self.truth and t in self.odom and t in self.progress)
        prev = max(s for s in self.truth.keys() & self.odom.keys() if s < t)
        dt = (t - prev) * 1.e-9
        # Ground truth includes the translation. Published velocity and wheel odometry
        # must include only the physical motion during this sample.
        a, b = [pose(self.truth[s].pose.pose) for s in (prev, t)]
        v = self.truth[t].twist.twist.linear
        assert hypot(b[0]-a[0]-dx-v.x*dt, b[1]-a[1]-dy-v.y*dt) < .0001
        assert hypot(v.x, v.y) < .35
        assert abs(remainder(b[2]-a[2], 2*pi)) <= 1.3*dt
        u, w = [pose(self.odom[s].pose.pose) for s in (prev, t)]
        # Rotate the wheel displacement into map coordinates using the pre-jump
        # orientation. Drift within a single 20 ms sample should be submillimetre.
        theta = a[2] - u[2]
        ox, oy = w[0] - u[0], w[1] - u[1]
        assert hypot(b[0]-a[0]-dx - (ox*cos(theta)-oy*sin(theta)),
                     b[1]-a[1]-dy - (ox*sin(theta)+oy*cos(theta))) < .001
        assert abs(remainder(w[2]-u[2], 2*pi)) <= 1.3*dt
        # Check the transform actually consumed by the controller, including
        # rotation of the odometry origin when wheel drift is enabled.
        self.wait(lambda: t in self.transforms)
        tf = self.transforms[t]
        yaw = 2 * atan2(tf.rotation.z, tf.rotation.w)
        mapped = (tf.translation.x + cos(yaw)*w[0] - sin(yaw)*w[1],
                  tf.translation.y + sin(yaw)*w[0] + cos(yaw)*w[1])
        assert dist(mapped, b[:2]) < .001
        return t

    def trial(self, label, path, mode='clean', rng=None):
        print(label, flush=True)
        future = self.send(path)
        self.wait(lambda: self.progress[max(self.progress)].id >= 0 or future.done())
        start = max(self.progress)
        count = 0
        delay = rng.uniform(.5, 3.) if rng else .5
        deadline = start + delay*1e9

        def inject():
            nonlocal count, deadline
            if future.done():
                return True
            if mode == 'clean' or (mode == 'bend' and count) or (mode == 'alternate' and count >= 2):
                return False
            t = max(self.progress)
            if self.progress[t].id < 0:
                return False
            if mode == 'arrival':
                if count or dist(self.current()[:2], path[-1][:2]) > .035:
                    return False
            elif t < deadline:
                return False
            if rng:
                radius, angle = rng.uniform(0., .05), rng.uniform(-pi, pi)
                dx, dy = radius*cos(angle), radius*sin(angle)
            else:
                dx, dy = 0., -.05 if count % 2 else .05
            applied = self.shift(dx, dy)
            if mode in ('bend', 'alternate'):
                assert self.progress[applied].id >= 0, 'jump cleared the segment queue'
            count += 1
            deadline = applied + (rng.uniform(.5, 3.) if rng else .55)*1e9
            return False

        self.wait(inject, 40.)
        result = future.result()
        assert result.status == GoalStatus.STATUS_SUCCEEDED, (label, result, self.current())
        reached = self.current()
        self.settle(.25)
        assert self.progress[max(self.progress)].id < 0
        assert dist(reached[:2], self.current()[:2]) < .0001, 'premature success'
        times = sorted(t for t in self.truth.keys() & self.progress.keys() if t >= start)
        trace = [pose(self.truth[t].pose.pose) for t in times]
        active = [self.progress[t].id >= 0 for t in times]
        stops = sum(not a and b for a, b in zip(active, active[1:]))
        turns = [self.truth[t].twist.twist.angular.z for t in times]
        turns = [v for v in turns if abs(v) > .02]
        reversals = sum(a*b < 0 for a, b in zip(turns, turns[1:]))
        peak = max(path_errors(path, trace, .001))
        mm, deg = error(self.current(), path[-1])
        print(f'  {count} jumps, {stops} restarts, {reversals} steering reversals, '
              f'peak deviation {peak:.2f} mm, goal {mm:.2f} mm {deg:.3f} deg', flush=True)
        assert peak <= (25 if mode == 'clean' else 150)
        assert mm <= (5 if mode == 'clean' else 65) and deg <= .5
        if mode == 'random':
            # Entering tolerance on the outbound leg must not complete the goal.
            assert min(dist(p[:2], path[1][:2]) for p in trace) <= .15
        if mode in ('arrival', 'bend', 'alternate'):
            assert stops == 0, 'unnecessary stop during localization correction'
            assert count == (2 if mode == 'alternate' else 1)
        return count

    def run_jumps(self, args):
        print(f'seed={args.seed}', flush=True)
        if not args.random_only:
            path = bend(self.current())
            self.trial('forward bend', path, 'bend')
            if args.smoke:
                return
            self.trial('reverse wobble', [self.current(), *path[-2::-1]], 'alternate')
            x, y, h = self.current()
            self.trial('final approach', [(x, y, h), (x+.35, y, h)], 'arrival')
            self.obstacle(lambda: self.shift(0., -.03))
            self.trial('return', [self.current(), (x, y, h)])
        rng = Random(args.seed)
        start = self.current()
        x, y, h = start
        # A long enough run for the first random jump even at the maximum delay.
        target = (x+.60, y, h)
        count = self.trial('random out and back', [start, target, start], 'random', rng)
        assert count, 'no random jumps applied'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--smoke', action='store_true', help='one 5 cm shift on a bend')
    modes.add_argument('--random-only', action='store_true', help='only the seeded random trial')
    args = parser.parse_args()
    rclpy.init(args=[])
    try:
        check = JumpCheck(rclpy.create_node('check_segment_jumps'))
        try:
            check.run_jumps(args)
        finally:
            check.shutdown()
    except KeyboardInterrupt:
        pass
