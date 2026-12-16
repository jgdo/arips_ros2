"""Replay only odometry, never recorded commands or TF, on isolated local domains."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

os.environ.update(RMW_IMPLEMENTATION='rmw_cyclonedds_cpp', ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST')

import rclpy
from rclpy.serialization import deserialize_message
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
import rosbag2_py as bag
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Bool
from tf2_msgs.msg import TFMessage


def summary(messages):
    def yaw(m):
        q = m.pose.pose.orientation
        return 2 * math.atan2(q.z, q.w)

    a, b = (m.pose.pose.position for m in (messages[0], messages[-1]))
    angle = sum(math.remainder(yaw(v)-yaw(u), math.tau) for u, v in zip(messages, messages[1:]))
    return math.hypot(b.x-a.x, b.y-a.y), math.degrees(angle)


def replay(args):
    reader = bag.SequentialReader()
    case = 'straight' if args.case == 'faults' else args.case
    reader.open(bag.StorageOptions(uri=str(args.root / ('odom_test_' + case)),
                                   storage_id='mcap'), bag.ConverterOptions('', ''))
    topics = ['/wheel_odom', '/csm_odom']
    reader.set_filter(bag.StorageFilter(topics=topics))
    events = []
    while reader.has_next():
        topic, raw, stamp, _ = reader.read_next_ext()
        events.append((stamp, topic, deserialize_message(raw, Odometry)))
    events.sort(key=lambda e: e[0])
    if args.case == 'faults':
        start = events[0][0]
        events = [(t, k, m) for t, k, m in events
                  if k != '/csm_odom' or not 4 < (t-start)*1e-9 < 6]
        spike = next(m for t, k, m in events if k == '/csm_odom' and t-start > 8e9)
        spike.pose.pose.position.x += 5.0
    rclpy.init()
    node = rclpy.create_node('fusion_replay')
    pubs = {name: node.create_publisher(Odometry, name, 50) for name in topics}
    clock = node.create_publisher(Clock, '/clock', 10)
    fused, flags, transforms, adjusted = [], [], [], []
    node.create_subscription(TFMessage, '/tf', lambda m: transforms.extend(m.transforms), qos_profile_sensor_data)
    node.create_subscription(Odometry, '/csm_odom/adjusted', adjusted.append, 100)
    node.create_subscription(Odometry, '/odom', fused.append, 200)
    node.create_subscription(Bool, '/wheel_slip', lambda m: flags.append(m.data), 100)
    proc = subprocess.Popen(['ros2', 'launch', 'arips_launch', 'odom_fusion.launch.py',
                             'use_sim_time:=true', 'publish_tf:=' + str(args.case == 'faults').lower(),
                             'enable_slip_detection:=' + str(not args.baseline).lower()],
                            start_new_session=True, stdout=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 10
        while not (all(p.get_subscription_count() for p in pubs.values()) and
                   node.count_publishers('/odom') and node.count_subscribers('/wheel_odom/adjusted')):
            clock.publish(Clock(clock=Time(nanoseconds=events[0][0]).to_msg()))
            if time.monotonic() > deadline or proc.poll() is not None:
                raise RuntimeError(node.get_topic_names_and_types())
            rclpy.spin_once(node, timeout_sec=0.02)
        start = events[0][0]
        i = 0
        wall = time.monotonic()
        for tick in range(start, events[-1][0]+300_000_000, 10_000_000):
            clock.publish(Clock(clock=Time(nanoseconds=tick).to_msg()))
            while i < len(events) and events[i][0] <= tick:
                _, name, msg = events[i]
                pubs[name].publish(msg)
                i += 1
            end = wall + (tick-start)*1e-9/args.rate
            while (remaining := end-time.monotonic()) > 0:
                rclpy.spin_once(node, timeout_sec=remaining)
        wheel, laser = [[m for _, k, m in events if k == name] for name in topics]
        slips = sum(v and not u for u, v in zip([False]+flags, flags))
        print(args.case, 'distance(m), yaw(deg):', *(tuple(round(v, 4) for v in summary(x))
              for x in (wheel, laser, fused)), 'episodes:', slips, 'flags:', len(flags),
              'of', len(wheel), 'outputs:', len(fused), flush=True)
        assert len(flags) == len(wheel)
        assert len(fused) > 40 * (events[-1][0]-start)*1e-9
        assert all(m.header.frame_id == 'odom' and m.child_frame_id == 'arips_wheel_center'
                   for m in fused)
        distance, angle = summary(fused)
        assert math.isfinite(distance) and math.isfinite(angle)
        if args.case == 'faults':
            print('TF samples:', len(transforms), set((t.header.frame_id, t.child_frame_id)
                                                      for t in transforms))
            assert transforms and all(t.header.frame_id == 'odom' and
                                      t.child_frame_id == 'arips_wheel_center' for t in transforms)
            assert adjusted and all(m.header.stamp != spike.header.stamp for m in adjusted)
            assert adjusted[-1].header.stamp == laser[-1].header.stamp
            during = [m for m in fused if 4.2 < (Time.from_msg(m.header.stamp).nanoseconds-start)*1e-9 < 5.9]
            assert len(during) > 25 and summary(during)[0] > 0.1
        else:
            assert not transforms
        if case == 'straight':
            assert 1.9 < distance < 2.1
        if case == 'loop':
            assert distance < 0.08
        if case == '360rot':
            assert abs(angle+360) < 5
        if case == 'stationary':
            assert distance < 0.005
        if case == 'wheel_slip' and not args.baseline:
            assert distance < 0.08
            starts = [(Time.from_msg(w.header.stamp).nanoseconds-start)*1e-9
                      for w, u, v in zip(wheel, [False]+flags, flags) if v and not u]
            print('Slip onset (s):', [round(t, 2) for t in starts])
            assert all(lo < t < hi for t, (lo, hi) in zip(starts, [(3, 5), (8, 10), (12, 15)]))
        assert slips == (3 if args.case == 'wheel_slip' and not args.baseline else 0)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        proc.wait(timeout=10)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--rate', type=float, default=5.)
    parser.add_argument('--case')
    parser.add_argument('--baseline', action='store_true')
    args = parser.parse_args()
    cases = ['many_8', 'loop', 'stationary', 'straight', '360rot', 'wheel_slip', 'faults']
    if args.case:
        os.environ['ROS_DOMAIN_ID'] = str(81 + cases.index(args.case))
        replay(args)
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda case: subprocess.run(
                [sys.executable, *sys.argv, '--case', case], check=True), cases))
