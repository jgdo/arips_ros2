"""Replay recorded sensors only, with parallel raw and corrected CSM on isolated domains."""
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

from ament_index_python.packages import get_package_prefix, get_package_share_directory
import rclpy
from rclpy.serialization import deserialize_message
from rclpy.time import Time
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
import rosbag2_py as bag
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool
from tf2_msgs.msg import TFMessage
from replay import summary


def executable(pkg, name):
    return str(Path(get_package_prefix(pkg)) / 'lib' / pkg / name)


def sweep_error(inputs, scans, transforms, dynamic):
    """Approximate RViz decay in odom using recorded TF, not a new registration."""
    import numpy as np
    from scipy.spatial import cKDTree

    def stamp(m):
        return Time.from_msg(m.header.stamp).nanoseconds * 1e-9

    def pose(m):
        tr = m.transform
        return (tr.translation.x + 1j * tr.translation.y,
                2 * math.atan2(tr.rotation.z, tr.rotation.w))

    static = {f.child_frame_id: pose(f) for f in transforms}
    base, yaw = static['base_link']
    laser, rotation = static['laser_frame']
    mount = base + laser * np.exp(1j * yaw)
    samples = sorted((stamp(f), *pose(f)) for f in dynamic
                     if f.header.frame_id == 'odom' and f.child_frame_id == 'arips_wheel_center')
    times, position, angles = map(np.asarray, zip(*samples))
    angles = np.unwrap(angles)
    mid = np.array([stamp(m) + m.scan_time / 2 for _, m in inputs])
    heading = np.interp(mid, times, angles)
    speed = np.gradient(heading, mid)
    pairs = []
    for n in np.flatnonzero(abs(speed) > 0.8):
        reverse = np.flatnonzero((speed * speed[n] < -0.65) & (abs(heading-heading[n]) < 0.12))
        if len(reverse):
            pairs.append((n, reverse[np.argmin(abs(reverse-n))]))
    assert len(pairs) >= 40

    def residual(shift):
        clouds = []
        for m in scans:
            ts = stamp(m) + (shift if m.time_increment == 0 else 0)
            r = np.asarray(m.ranges)
            a = m.angle_min + np.arange(len(r)) * m.angle_increment
            keep = (r > 0.25) & (r < 6)
            local = mount + r[keep] * np.exp(1j * (a[keep] + yaw + rotation))
            z = np.interp(ts, times, position) + local * np.exp(1j * np.interp(ts, times, angles))
            clouds.append(np.c_[z.real, z.imag])
        return np.median([np.median(cKDTree(clouds[b]).query(clouds[a])[0]) for a, b in pairs])

    old, new = residual(-0.070), residual(0)
    print(f'{len(pairs)} opposite sweeps, median nearest point at -70 ms / midpoint: '
          f'{1000*old:.1f} / {1000*new:.1f} mm', flush=True)
    assert new < 0.020 and new < old / 2


def run(args):
    bag_name = 'lidar_test_back_forth' if args.case == 'back_forth' else 'odom_test_' + args.case
    reader = bag.SequentialReader()
    reader.open(bag.StorageOptions(uri=str(args.root / bag_name),
                                   storage_id='mcap'), bag.ConverterOptions('', ''))
    # Older recordings predate the /scan_raw driver remap.
    names = {topic.name for topic in reader.get_all_topics_and_types()}
    scan_topic = '/scan_raw' if '/scan_raw' in names else '/scan'
    types = {scan_topic: LaserScan, '/wheel_odom': Odometry, '/tf_static': TFMessage}
    dynamic = []
    if args.case == 'back_forth':
        types['/tf'] = TFMessage
    reader.set_filter(bag.StorageFilter(topics=list(types)))
    events, transforms = [], []
    while reader.has_next():
        topic, raw, stamp, _ = reader.read_next_ext()
        msg = deserialize_message(raw, types[topic])
        if topic == '/tf':
            dynamic.extend(msg.transforms)
        elif topic == '/tf_static':
            transforms.extend(msg.transforms)
        else:
            events.append((stamp, topic, msg))
    events.sort(key=lambda e: e[0])
    start = events[0][0]
    rclpy.init()
    node = rclpy.create_node('deskew_replay')
    pubs = {scan_topic: node.create_publisher(LaserScan, '/scan_raw', 50),
            '/wheel_odom': node.create_publisher(Odometry, '/wheel_odom', 50)}
    static = node.create_publisher(TFMessage, '/tf_static', QoSProfile(
        depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    static.publish(TFMessage(transforms=transforms))
    clock = node.create_publisher(Clock, '/clock', 10)
    raw, corrected, fused, flags, scans, delays = [], [], [], [], [], []
    node.create_subscription(Odometry, '/raw_odom', raw.append, 100)
    node.create_subscription(Odometry, '/csm_odom', corrected.append, 100)
    node.create_subscription(Odometry, '/odom', fused.append, 200)
    node.create_subscription(Bool, '/wheel_slip', lambda m: flags.append(m.data), 100)
    inputs = [(t,m) for t,k,m in events if k == scan_topic]

    def receive(m):
        delays.append((tick-inputs[len(scans)][0])*1e-6)
        scans.append(m)

    node.create_subscription(LaserScan, '/dscan', receive, qos_profile_sensor_data)
    config = Path(get_package_share_directory('arips_launch')) / 'params/laser_deskew.yaml'
    offset = -0.045 if args.offset is None else args.offset
    adjusted = []
    node.create_subscription(Odometry, '/csm_odom/adjusted', adjusted.append, 100)
    commands = [['ros2', 'launch', 'arips_launch', 'odom_fusion.launch.py', 'use_sim_time:=true',
                 f'csm_time_offset:={offset}'],
                [executable('arips_odom_fusion', 'laser_deskew_node'), '--ros-args',
                 '--params-file', str(config), '-p', 'use_sim_time:=true']]
    if args.forward:
        commands[-1].extend(['-p', 'reverse_scan_time:=false'])
    for name, value in [('scan_phase_offset', args.phase), ('scan_time_offset', args.offset),
                        ('reference_time_fraction', args.reference)]:
        if value is not None:
            commands[-1].extend(['-p', f'{name}:={value}'])
    reference = 0.5 if args.reference is None else args.reference
    for scan, odom in [('scan_raw', 'raw_odom'), ('dscan', 'csm_odom')]:
        commands.append([executable('ros2_laser_scan_matcher', 'laser_scan_matcher'), '--ros-args',
                         '-r', '__node:=' + odom + '_matcher', '-r', 'scan:=' + scan,
                         '-p', 'publish_odom:=/' + odom, '-p', 'publish_tf:=false',
                         '-p', 'base_frame:=arips_wheel_center', '-p', 'laser_frame:=laser_frame',
                         '-p', 'odom_frame:=odom', '-p', 'use_sim_time:=true'])
    processes = []
    try:
        for cmd in commands:
            processes.append(subprocess.Popen(cmd, start_new_session=True, stdout=subprocess.DEVNULL,
                                              stderr=None if args.verbose else subprocess.DEVNULL))
        deadline = time.monotonic() + 12
        while not (all(p.get_subscription_count() >= 2 for p in pubs.values()) and
                   node.count_publishers('/odom') and node.count_subscribers('/wheel_odom/adjusted')
                   and node.count_publishers('/dscan') and
                   node.count_subscribers('/dscan') >= 2 and
                   static.get_subscription_count() >= 3):
            clock.publish(Clock(clock=Time(nanoseconds=start-100_000_000).to_msg()))
            if time.monotonic() > deadline or any(p.poll() is not None for p in processes):
                raise RuntimeError(node.get_topic_names_and_types())
            rclpy.spin_once(node, timeout_sec=0.02)
        static.publish(TFMessage(transforms=transforms))
        i = 0
        wall = time.monotonic()
        for tick in range(start-100_000_000, events[-1][0]+400_000_000, 5_000_000):
            clock.publish(Clock(clock=Time(nanoseconds=tick).to_msg()))
            while i < len(events) and events[i][0] <= tick:
                _, name, msg = events[i]
                pubs[name].publish(msg)
                i += 1
            end = wall + (tick-start+100_000_000)*1e-9/args.rate
            while (remaining := end-time.monotonic()) > 0:
                rclpy.spin_once(node, timeout_sec=remaining)
        assert len(scans) == len(inputs), (len(scans), len(inputs))
        count = valid = lost = 0
        expected_csm_stamps = set()
        for (_, src), out in zip(inputs, scans):
            assert src.header.frame_id == out.header.frame_id == 'laser_frame'
            assert len(src.ranges) == len(out.ranges) and src.scan_time == out.scan_time
            dt = (Time.from_msg(out.header.stamp)-Time.from_msg(src.header.stamp)).nanoseconds
            if out.time_increment == 0 and src.time_increment > 0:
                count += 1
                assert abs(dt - (reference*(len(src.ranges)-1)*src.time_increment)*1e9) < 3
                n = sum(map(math.isfinite, src.ranges))
                valid += n
                lost += n - sum(map(math.isfinite, out.ranges))
            else:
                assert dt == 0 and src.ranges.tobytes() == out.ranges.tobytes()
            csm_stamp = Time.from_msg(out.header.stamp).nanoseconds
            expected_csm_stamps.add(csm_stamp)
            if args.case == 'stationary':
                assert src.ranges.tobytes() == out.ranges.tobytes()
        slips = sum(v and not u for u,v in zip([False]+flags,flags))
        assert valid and raw and corrected and fused, 'Missing output; retry with --verbose'
        print(args.case, 'corrected/total', count, len(inputs), 'lost %', round(100*lost/valid,2),
              'median delay ms', round(sorted(delays)[len(delays)//2],1), 'slips', slips,
              'raw/corrected/fused (count, m, deg)',
              *((len(x), *[round(v,4) for v in summary(x)]) for x in [raw, corrected, fused]),
              flush=True)
        if args.case == 'back_forth':
            sweep_error(inputs, scans, transforms, dynamic)
        assert all(any(Time.from_msg(m.header.stamp).nanoseconds + d in expected_csm_stamps
                       for d in (-1, 0, 1)) for m in corrected)
        assert adjusted and all(Time.from_msg(m.header.stamp).nanoseconds - round(offset * 1e9)
                                in expected_csm_stamps for m in adjusted)
        assert lost / valid < 0.02
        if args.case == '360rot':
            assert abs(summary(corrected)[1] + 360) < 2
        if args.case == 'loop':
            assert summary(corrected)[0] < 0.06
        assert count > len(inputs)*(0.5 if args.case == 'wheel_slip' else 0.95) and min(len(raw),len(corrected)) >= len(inputs)*0.95
        assert len(fused) > len(inputs)*3 and slips == (3 if args.case == 'wheel_slip' else 0)
    finally:
        for p in processes:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
        for p in processes:
            p.wait(timeout=10)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--rate', type=float, default=3.)
    parser.add_argument('--case')
    parser.add_argument('--forward', action='store_true')
    parser.add_argument('--offset', type=float)
    parser.add_argument('--reference', type=float)
    parser.add_argument('--phase', type=float)
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    cases = ['many_8', 'loop', 'stationary', 'straight', '360rot', 'wheel_slip']
    if (args.root / 'lidar_test_back_forth').exists():
        cases.append('back_forth')
    if args.case:
        os.environ['ROS_DOMAIN_ID'] = str(91 + cases.index(args.case))
        run(args)
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda case: subprocess.run(
                [sys.executable, *sys.argv, '--case', case], check=True), cases))
