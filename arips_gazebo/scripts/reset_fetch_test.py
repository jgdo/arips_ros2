#!/usr/bin/env python3
"""Reset the Gazebo lu world for fetching objects from the table.

Steps:
  1. Check that the door is open. If not, stop with an error: the robot must not open it here.
  2. Cancel all running NavigateToPose goals and stop the robot.
  3. Put the cube and the screwdriver back to their poses in worlds/lu.sdf.
  4. Teleport the robot. The arm, the claw and the Kinect are not moved.

usage:
  ros2 run arips_gazebo reset_fetch_test.py [--pose office|hallway]

Requires a running simulation (arips_gazebo startup.launch.py world:=lu door_open:=true).
"""

import argparse
import math
import os
import sys
import xml.etree.ElementTree as ET

import rclpy
from ament_index_python.packages import get_package_share_directory
from open_door import OPEN_DEG
from reset_door_test import START_X, START_Y, START_YAW_DEG, ResetDoorTest, gz

POSES = {
    'office': (START_X, START_Y, START_YAW_DEG),
    'hallway': (-0.6567, 3.1619, 13.26),
}
TRIES = 3  # calls of the gz CLI sometimes time out while it discovers the world
OBJECTS = ('green_cube', 'screwdriver')


def object_poses(world):
    """{name: (x, y, z, roll, pitch, yaw)} from the world file."""
    path = os.path.join(get_package_share_directory('arips_gazebo'), 'worlds', f'{world}.sdf')
    return {model.get('name'): tuple(map(float, model.find('pose').text.split()))
            for model in ET.parse(path).getroot().find('world').iter('model')
            if model.get('name') in OBJECTS}


def place(world, name, pose):
    """Set the pose of an upright model."""
    x, y, z, _, _, yaw = pose
    out = gz(['service', '-s', f'/world/{world}/set_pose', '--reqtype', 'gz.msgs.Pose',
              '--reptype', 'gz.msgs.Boolean', '--timeout', '3000', '--req',
              f'name: "{name}", position: {{x: {x}, y: {y}, z: {z}}}, '
              f'orientation: {{z: {math.sin(yaw / 2)}, w: {math.cos(yaw / 2)}}}'])
    return 'true' in out


def retry(action):
    return any(action() for _ in range(TRIES))


def reset(node):
    """Returns an error text, '' on success."""
    args = node.args
    for _ in range(TRIES):
        angle = node.leaf_angle_deg()
        if angle is not None:
            break
    else:
        return f'no door in the world "{args.world}", is the simulation running?'
    if angle < OPEN_DEG:
        return (f'the door is only {angle:.0f} deg open. Start the simulation with '
                'door_open:=true or run open_door.py')
    node.cancel_navigation()
    for name, pose in object_poses(args.world).items():
        if not retry(lambda: place(args.world, name, pose)):
            return f'cannot place {name}'
    x, y, yaw = POSES[args.pose]
    if not retry(lambda: node.teleport_robot(x, y, math.radians(yaw))):
        return 'cannot teleport the robot'
    node.get_logger().info(f'Robot in the {args.pose} at ({x:.2f}, {y:.2f}), {yaw:.0f} deg, '
                           f'objects on the table, door open ({angle:.0f} deg)')
    return ''


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--pose', choices=POSES, default='office')
    parser.add_argument('--world', default='lu')
    parser.add_argument('--robot', default='arips')
    parser.add_argument('--door', default='door')
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=[sys.argv[0]] + ros_args)
    try:
        error = reset(ResetDoorTest(args))
    except KeyboardInterrupt:
        error = 'interrupted'
    if error:
        sys.exit(f'Reset failed: {error}')


if __name__ == '__main__':
    main()
