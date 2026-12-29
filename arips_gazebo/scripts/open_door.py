#!/usr/bin/env python3
"""Swing the door of a Gazebo world fully open with a torque on the leaf, without the robot.

Waits until the world runs. Fails (exit code 1) if the door does not stay open.

usage:
  ros2 run arips_gazebo open_door.py [--world lu] [--door door]
"""

import argparse
import sys
import time

from reset_door_test import GazeboWorld

OPENING_TORQUE = 4.0  # [Nm] about the hinge, positive opens
OPEN_DEG = 90.0  # smallest angle that counts as open
WORLD_TIMEOUT_S = 90.0
OPEN_TIMEOUT_S = 30.0


class Door(GazeboWorld):
    def __init__(self, args):
        self.args = args

    def wait_until(self, ready, timeout):
        """Poll the leaf angle; returns the last one, None without the world."""
        deadline, last = time.monotonic() + timeout, None
        while time.monotonic() < deadline:
            angle = self.leaf_angle_deg()
            if angle is not None and ready(angle, last):
                return angle
            last = angle
            time.sleep(0.5)
        return last

    def open(self):
        """Returns an error text, '' if the door is open."""
        if self.wait_until(lambda angle, last: True, WORLD_TIMEOUT_S) is None:
            return f'no door "{self.args.door}" in the running world "{self.args.world}"'
        self.set_door_torque(OPENING_TORQUE)
        try:
            self.wait_until(lambda angle, last: angle > OPEN_DEG and last is not None
                            and abs(angle - last) < 0.5, OPEN_TIMEOUT_S)
        finally:
            self.clear_door_torque()
        time.sleep(1.0)
        angle = self.leaf_angle_deg()
        if angle is None or angle < OPEN_DEG:
            return f'the door leaf is at {angle} deg instead of more than {OPEN_DEG:.0f} deg'
        print(f'The door is open, leaf at {angle:.0f} deg', flush=True)
        return ''


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--world', default='lu')
    parser.add_argument('--door', default='door')
    args, _ = parser.parse_known_args()
    error = Door(args).open()
    if error:
        sys.exit(f'Opening the door failed: {error}')


if __name__ == '__main__':
    main()
