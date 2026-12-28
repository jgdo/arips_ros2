"""Run the five README tuning routes in an isolated map_tuning Stage world."""
import argparse
import csv
from math import atan2, cos, degrees, hypot, pi, radians, sin

import rclpy
from action_msgs.msg import GoalStatus
from arips_controller_msgs.msg import SegmentDiagnostics
from geometry_msgs.msg import PoseStamped

from check_navigation import Check, error, path_errors, pose, stamp, stamped

START = (-2.1, 3.4, 0.)
TURN = (-1.108, 2.364, 2 * atan2(1., -.026))
CORNER = (.122, 2.124, 2 * atan2(.696, -.718))
END = (2.491, 4.389, 2 * atan2(.006, 1.))
ROUTES = [
    (START, (.5, 3.4, 0.)),
    ((-1.175, 3.441, 0.), TURN),
    ((-1.354, 3.330, 2 * atan2(.024, 1.)), CORNER),
    (CORNER, END),
    (END, (-.484, 4.272, 2 * atan2(.999, .036))),
]


def check_arrival(check):
    """Drive a straight into a 0.5 m radius bend with no requested pivot."""
    x, y, _ = check.current()
    path = [(x, y, 0.), (x + .7, y, 0.)]
    for i in range(1, 61):
        yaw = -i * pi / 120
        path.append((x + .7 - .5 * sin(yaw), y + .5 * (cos(yaw) - 1), yaw))
    begin = max(check.truth)
    result = check.result(check.send(path), 20.)
    assert result.status == GoalStatus.STATUS_SUCCEEDED
    check.settle(.3)
    xy, yaw = error(check.current(), path[-1])
    trace = []
    slow_turn = 0.
    speeds = []
    remaining = 0.
    previous = begin
    min_speed = float('inf')
    for t, m in sorted(check.truth.items()):
        if t <= begin:
            continue
        p = pose(m.pose.pose)
        trace.append(p)
        v = m.twist.twist.linear
        speed = hypot(v.x, v.y)
        if x + .4 < p[0] < x + .95:
            min_speed = min(speed, min_speed)
        # Count pivots and near-stops separately from the requested 5 cm/s crawl.
        speeds.append((speed, (t - previous) * 1e-9))
        if speed < .04:
            slow_turn += abs(m.twist.twist.angular.z) * (t - previous) * 1e-9
        previous = t
    crawl = []
    for speed, dt in reversed(speeds):
        # Integrate actual travel back from the stop, including the final bend.
        if remaining <= .05:
            crawl.append(speed)
        if remaining <= .35:
            cap = .05 + .25 * max(0., remaining - .05) / .30
            assert speed <= cap + .005, (remaining, speed, cap)
        remaining += speed * dt
    assert .045 < max(crawl) <= .051
    deviation = max(path_errors(path, trace, .001))
    print(f'90 degree arrival, min bend speed {min_speed:.3f} m/s, '
          f'crawl peak {max(crawl):.4f} m/s, peak deviation {deviation:.2f} mm, '
          f'low-speed turn {degrees(slow_turn):.2f} deg, '
          f'goal {xy:.2f} mm {yaw:.3f} deg')
    assert .20 < min_speed < float('inf')
    assert deviation <= 100 and degrees(slow_turn) < 5
    assert xy <= 5 and radians(yaw) <= .004


def run(check, writer):
    teleport = check.node.create_publisher(PoseStamped, 'teleport', 1)
    diagnostics = []
    check.node.create_subscription(SegmentDiagnostics, 'arips_controller/segment_diagnostics',
                                   diagnostics.append, 100)
    check.wait(lambda: teleport.get_subscription_count() > 0)
    writer.writerow(['route', 'time', 'speed', 'yaw_rate', 'command', 'rotation', 'queue', 'id'])
    passed = True
    for i, (start, goal) in enumerate(ROUTES, 1):
        teleport.publish(stamped(*start))
        check.wait(lambda: all(a < b for a, b in zip(error(check.current(), start), (1., .1))))
        check.settle(.7)
        diagnostics.clear()
        begin = max(check.truth)
        result = check.result(check.send([goal]), 70.)
        check.settle(.3)
        xy, yaw = error(check.current(), goal)
        print(i, result.status, check.current(), 'mm, deg:', xy, yaw, flush=True)
        passed &= result.status == GoalStatus.STATUS_SUCCEEDED and xy <= 65 and radians(yaw) <= .004
        assert diagnostics
        j = 0
        for t, m in sorted(check.truth.items()):
            if t < begin:
                continue
            while j + 1 < len(diagnostics) and stamp(diagnostics[j+1]) <= t:
                j += 1
            d = diagnostics[j]
            writer.writerow([i, (t-begin)*1e-9,
                             hypot(m.twist.twist.linear.x, m.twist.twist.linear.y),
                             m.twist.twist.angular.z,
                             d.linear_velocity, d.angular_velocity, d.queue_remaining, d.executing_id])
    assert passed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--arrival', action='store_true', help='check a curved 90 degree arrival')
    mode.add_argument('--csv', help='record the five tuning routes in this CSV file')
    args = parser.parse_args()
    rclpy.init(args=[])
    try:
        check = Check(rclpy.create_node('check_tuning_routes'))
        try:
            if args.arrival:
                check_arrival(check)
            else:
                with open(args.csv, 'w', newline='') as output:
                    run(check, csv.writer(output))
        finally:
            check.shutdown()
    except KeyboardInterrupt:
        pass
