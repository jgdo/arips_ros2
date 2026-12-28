"""Exercise full map replacements on a fresh isolated map_tuning Stage launch."""
from copy import deepcopy
from math import cos, dist, hypot, sin
from os import environ

from action_msgs.msg import GoalStatus
from arips_controller_msgs.msg import SegmentDiagnostics
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile

from check_navigation import Check, error, pose, stamped


def approach():
    # A gentle curve, straight and tightening turn ending at a repeated XY.
    x, y, h = -1.6, 2.4, 0.
    path = [(x, y, h)]
    for count, curvature in [(7, .85), (13, 0.), (7, 2.), (3, 4.)]:
        for _ in range(count):
            x += .05 * cos(h + .025 * curvature)
            y += .05 * sin(h + .025 * curvature)
            h += .05 * curvature
            path.append((x, y, h))
    path.append((x, y, h + .23))
    return path


def run(check):
    node = check.node
    diagnostics = []
    node.create_subscription(SegmentDiagnostics, 'arips_controller/segment_diagnostics',
                             diagnostics.append, 100)
    check.wait(lambda: diagnostics and 0 <= diagnostics[-1].last_scan_age < .5)
    maps = []
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(OccupancyGrid, 'map', maps.append, qos)
    teleport = node.create_publisher(PoseStamped, 'teleport', 1)
    check.wait(lambda: maps and teleport.get_subscription_count())
    original = maps[0]
    publisher = node.create_publisher(OccupancyGrid, 'map', qos)
    check.wait(lambda: publisher.get_subscription_count() >= 3)

    def publish(grid):
        grid.header.stamp = check.truth[max(check.truth)].header.stamp
        publisher.publish(grid)

    path = approach()
    teleport.publish(stamped(*path[0]))
    check.wait(lambda: error(check.current(), path[0])[0] < 1)
    check.settle(.7)
    start = max(check.truth)
    future = check.send(path)
    count = 0

    def refresh():
        nonlocal count
        if future.done():
            return True
        # Vary phase relative to the 10 Hz local costmap.
        if max(check.truth) - start >= 330000000 + count * 1010000000:
            publish(original)
            count += 1
        return False

    check.wait(refresh, 20.)
    assert future.result().status == GoalStatus.STATUS_SUCCEEDED
    check.settle(.3)
    assert count >= 5 and not any(m.id < 0 for m in check.sent)
    speeds = []
    for t, m in check.truth.items():
        p = pose(m.pose.pose)
        if t > start and dist(p[:2], path[0][:2]) > .2 and dist(p[:2], path[-1][:2]) > .4:
            v = m.twist.twist.linear
            speeds.append(hypot(v.x, v.y))
    mm, deg = error(check.current(), path[-1])
    print(f'{count} refreshes, minimum cruise speed {min(speeds):.3f} m/s, '
          f'goal {mm:.2f} mm {deg:.3f} deg')
    assert min(speeds) > .18 and mm <= 5 and deg <= .5

    assert all(not m.brake_reason for m in diagnostics)
    assert any(m.static_layer_current and m.obstacle_layer_current and m.inflation_layer_current
               for m in diagnostics)
    forced = [b for a, b in zip(diagnostics, diagnostics[1:])
              if b.costmap_refresh_count > a.costmap_refresh_count]
    assert forced and any(not m.static_layer_current for m in forced)
    assert all(m.costmap_update_duration_ms > 0 for m in forced)
    assert diagnostics[-1].costmap_update_duration_ms == forced[-1].costmap_update_duration_ms
    print(f'{len(forced)} forced updates observed, last took '
          f'{forced[-1].costmap_update_duration_ms:.3f} ms, '
          f'scan age {diagnostics[-1].last_scan_age:.3f} s')

    # A changed grid must still stop already queued motion.
    start = (-2.1, 3.4, 0.)
    teleport.publish(stamped(*start))
    check.wait(lambda: error(check.current(), start)[0] < 1)
    check.settle(.7)
    future = check.send([start, (-1.35, 3.4, 0.)])
    check.wait(lambda: check.current()[0] > -2.05)
    grid = deepcopy(original)
    origin = grid.info.origin.position
    ix = int((-1.75 - origin.x) / grid.info.resolution)
    iy = int((3.4 - origin.y) / grid.info.resolution)
    for j in range(iy - 1, iy + 2):
        grid.data[j * grid.info.width + ix] = 100
    before = len(check.sent)
    try:
        publish(grid)
        check.wait(lambda: any(m.id < 0 for m in check.sent[before:]), 2.)
        check.settle(.4)
        assert not future.done() and check.progress[max(check.progress)].id < 0
    finally:
        publish(original)
    assert check.result(future).status == GoalStatus.STATUS_SUCCEEDED
    check.settle(.3)
    assert diagnostics[-1].brake_reason == 'collision in sent queue', diagnostics[-1]
    print('Changed map stopped queued motion and clearing it allowed completion')
    restart = check.current()
    future = check.send([restart, (restart[0] + .1, *restart[1:])])
    assert check.result(future).status == GoalStatus.STATUS_SUCCEEDED
    check.settle(.2)
    assert not diagnostics[-1].brake_reason
    print('Brake reason retained after recovery and reset on next goal')


if __name__ == '__main__':
    if environ.get('ROS_DOMAIN_ID') != '42':
        raise RuntimeError('Run only in isolated Stage on ROS domain 42')
    rclpy.init(args=[])
    try:
        check = Check(rclpy.create_node('check_map_refresh'))
        try:
            run(check)
        finally:
            check.shutdown()
    except KeyboardInterrupt:
        pass
