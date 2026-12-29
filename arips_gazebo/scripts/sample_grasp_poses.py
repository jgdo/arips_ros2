#!/usr/bin/env python3
"""Sample robot poses for testing object detection at the table of the lu world.

The poses are 0.5-1.5 m away from the green cube (arips_wheel_center to cube center), in free
space of the navigation map, with a free view over the front edge of the table, and the robot
faces the cube within 15 degrees. They cycle through near, middle and far. The same seed always
gives the same poses.

usage:
  ros2 run arips_gazebo sample_grasp_poses.py [--seed S] [--count N]    list the poses
  ros2 run arips_gazebo sample_grasp_poses.py [--seed S] --go I         teleport to pose I

Only --go needs the simulation (startup.launch.py world:=lu).
"""
import argparse
from math import atan2, cos, degrees, floor, hypot, pi, radians, sin
import os
from random import Random
import subprocess

from ament_index_python.packages import get_package_share_directory
import cv2
import numpy as np
import yaml

# Cube and table in worlds/lu.sdf; the map frame is the Gazebo world frame.
CUBE = (-.305, -.62)
TABLE_FRONT_X, TABLE_Y = -.425, (-1.749, -.299)
# Limits of near, middle and far
DISTANCES = (.5, .83, 1.17, 1.5)
MAX_HEADING_ERROR = radians(15.)
# Robot outline around arips_wheel_center, as in arips_launch/params/nav2.yaml
FOOTPRINT = np.array([
    [.094, -.087], [.094, .087], [-.029, .210], [-.203, .210],
    [-.326, .087], [-.326, -.087], [-.203, -.210], [-.029, -.210]])


class FreeSpace:
    def __init__(self, map_yaml):
        with open(map_yaml) as file:
            info = yaml.safe_load(file)
        image = cv2.imread(os.path.join(os.path.dirname(map_yaml), info['image']),
                           cv2.IMREAD_GRAYSCALE)
        self.free = (255 - image[::-1]) / 255. < info['free_thresh']  # row 0 at the lowest y
        self.resolution, self.origin = info['resolution'], info['origin'][:2]

    def is_free(self, x, y):
        col = floor((x - self.origin[0]) / self.resolution)
        row = floor((y - self.origin[1]) / self.resolution)
        rows, cols = self.free.shape
        return 0 <= row < rows and 0 <= col < cols and bool(self.free[row, col])

    def robot_fits(self, x, y, yaw):
        """Check the whole outline on a 1 cm grid, finer than the map cells."""
        outline = FOOTPRINT.astype(np.float32)
        rotation = np.array([[cos(yaw), -sin(yaw)], [sin(yaw), cos(yaw)]])
        grid = np.mgrid[-.33:.10:.01, -.21:.215:.01].reshape(2, -1).T
        inside = [p for p in grid
                  if cv2.pointPolygonTest(outline, (float(p[0]), float(p[1])), False) >= 0]
        points = np.vstack((inside, FOOTPRINT)) @ rotation.T + (x, y)
        return all(self.is_free(*p) for p in points)

    def sees_cube(self, x, y):
        """The line to the cube crosses the front edge of the table, with nothing before it."""
        if x >= TABLE_FRONT_X:
            return False
        end = (TABLE_FRONT_X - x) / (CUBE[0] - x)
        if not TABLE_Y[0] < y + end * (CUBE[1] - y) < TABLE_Y[1]:
            return False
        # The last map cell before the edge may already belong to the table
        steps = np.linspace(0., end, 200)
        points = [(x + s * (CUBE[0] - x), y + s * (CUBE[1] - y)) for s in steps]
        return all(self.is_free(*p) for p in points
                   if p[0] < TABLE_FRONT_X - self.resolution)


def sample_poses(space, seed, count):
    random, poses = Random(seed), []
    while len(poses) < count:
        zone = len(poses) % (len(DISTANCES) - 1)
        distance = random.uniform(DISTANCES[zone], DISTANCES[zone + 1])
        direction = random.uniform(-pi, pi)  # from the cube to the robot
        x, y = CUBE[0] + distance * cos(direction), CUBE[1] + distance * sin(direction)
        yaw = atan2(CUBE[1] - y, CUBE[0] - x)
        yaw += random.uniform(-MAX_HEADING_ERROR, MAX_HEADING_ERROR)
        if space.sees_cube(x, y) and space.robot_fits(x, y, yaw):
            poses.append((x, y, atan2(sin(yaw), cos(yaw))))
    return poses


def teleport(x, y, yaw):
    request = (f'name: "arips", position: {{x: {x}, y: {y}, z: 0.01}}, '
               f'orientation: {{z: {sin(yaw / 2)}, w: {cos(yaw / 2)}}}')
    reply = subprocess.run(
        ['gz', 'service', '-s', '/world/lu/set_pose', '--reqtype', 'gz.msgs.Pose',
         '--reptype', 'gz.msgs.Boolean', '--timeout', '3000', '--req', request],
        capture_output=True, text=True)
    if 'data: true' not in reply.stdout:
        raise SystemExit(f'Teleporting failed: {reply.stdout}{reply.stderr}')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--count', type=int, default=6)
    parser.add_argument('--go', type=int, metavar='I', help='teleport the robot to pose I')
    args = parser.parse_args()
    if args.go is not None and args.go < 0:
        parser.error('--go must not be negative')
    map_yaml = os.path.join(
        get_package_share_directory('arips_maps'), 'maps', 'lu_gazebo_nav_map.yaml')
    count = args.count if args.go is None else args.go + 1
    poses = sample_poses(FreeSpace(map_yaml), args.seed, count)
    for i, (x, y, yaw) in enumerate(poses):
        if args.go is None or i == args.go:
            print(f'{i}: x {x:.3f} y {y:.3f} yaw {degrees(yaw):.1f} deg, '
                  f'{hypot(x - CUBE[0], y - CUBE[1]):.2f} m from the cube')
    if args.go is not None:
        teleport(*poses[args.go])


if __name__ == '__main__':
    main()
