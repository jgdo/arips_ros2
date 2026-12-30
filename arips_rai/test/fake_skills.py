"""Fake object skill server for tests, on top of the fake navigation.

It keeps the state that matters: robot pose, Kinect tilt, arm, claw. Without a script every
possible step succeeds; impossible ones fail like on the robot, e.g. detecting while the Kinect
looks straight down. As the real server, it accepts a goal while it is busy and ends it at once
as aborted, aborts failed skills with a filled result, and cancels at any time.
"""

import math
import threading
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from arips_rai.skills import ACTIONS, PREFIX
from fake_nav import FakeNav

VIEWPOINTS = [(0.9, -0.6, math.pi), (-1.0, -0.4, 0.0), (0.0, 0.5, -math.pi / 2)]
IMAGE = cv2.imencode('.jpg', np.zeros((480, 640, 3), np.uint8))[1].tobytes()
DOCK = (-0.7, -0.62, 0.0)
OBJECTS = {'green cube': (-0.30, -0.62, 0.78), 'red black screwdriver': (-0.30, -0.87, 0.76)}


class FakeSkills:
    """script: outcomes of the next calls by skill, '' for success, else the failure reason.

    Special outcomes: 'lost' (prepare_drive, open_claw: the claw is empty), 'gap'
    (dock_at_object: docked is False), 'no table' (locate_object).
    """

    def __init__(self, node, nav: FakeNav):
        self.nav = nav
        self.duration = 0.02
        self.on_call = lambda name: None    # called when a skill ended or a 'drive' began
        nav.on_goal = self._check_drive
        self._running = threading.Lock()
        self.reset()
        self._servers = [
            ActionServer(node, action_type, PREFIX + name,
                         lambda goal, name=name: self._execute(name, goal),
                         callback_group=ReentrantCallbackGroup(),
                         cancel_callback=lambda _: CancelResponse.ACCEPT)
            for name, action_type in ACTIONS.items()]

    def reset(self, script: dict[str, list[str]] | None = None, objects=()):
        self.script = {name: list(outcomes) for name, outcomes in (script or {}).items()}
        self.objects = dict.fromkeys(objects, (0.0, -1.0, 0.76)) | OBJECTS
        self.calls = []         # (skill, succeeded, goal) in order
        self.violations = []
        self.tilt = -90.0
        self.folded = True
        self.held = ''
        self.dropped = []       # (object, position of the robot)
        self.located = ''
        self.docked = ''
        self.canceled = 0

    def close(self):
        for server in self._servers:
            server.destroy()

    @property
    def names(self) -> list[str]:
        return [name for name, _, _ in self.calls]

    def _check_drive(self):
        if self.tilt != -90.0 or not self.folded:
            self.violations.append(f'drive with tilt {self.tilt}, arm folded {self.folded}')
        self.located = self.docked = ''
        self.on_call('drive')

    def _execute(self, name, goal_handle):
        result = ACTIONS[name].Result()
        if not self._running.acquire(blocking=False):
            result.message = 'Busy: another skill is still running, wait for it or cancel it'
            goal_handle.abort()
            return result
        try:
            end = time.monotonic() + self.duration
            while time.monotonic() < end:
                if goal_handle.is_cancel_requested:
                    self.canceled += 1
                    if name == 'pick_object':
                        self.folded = False
                    result.message = 'Cancelled.'
                    goal_handle.canceled()
                    return result
                time.sleep(0.01)
            outcomes = self.script.get(name)
            outcome = outcomes.pop(0) if outcomes else ''
            problem = getattr(self, '_' + name)(goal_handle.request, result, outcome)
            result.success = not problem
            result.message = problem or result.message or 'Done.'
            self.calls.append((name, result.success, goal_handle.request))
            self.on_call(name)
            goal_handle.succeed() if result.success else goal_handle.abort()
            return result
        finally:
            self._running.release()

    # One method per skill. Each returns the reason of a failure or ''.

    def _prepare_drive(self, goal, result, outcome):
        if outcome == 'lost':
            self.held = outcome = ''
        if outcome:
            return outcome
        self.folded, self.tilt = True, -90.0
        result.holding = bool(self.held)
        result.message = 'The arm is folded and the Kinect looks down.'

    def _tilt_kinect(self, goal, result, outcome):
        if not outcome:
            self.tilt = goal.tilt_deg
        result.tilt_deg = self.tilt
        return outcome

    def _drive_to_viewpoint(self, goal, result, outcome):
        used = {(round(p.pose.position.x, 2), round(p.pose.position.y, 2)) for p in goal.tried}
        free = [pose for pose in VIEWPOINTS if pose[:2] not in used]
        if not free:
            return 'No free pose with a clear view that differs from those already tried.'
        x, y, yaw = free[0]
        self.folded, self.tilt, self.located, self.docked = True, -90.0, '', ''
        result.pose_found = True
        result.pose = PoseStamped()
        result.pose.header.frame_id = 'map'
        result.pose.pose.position = Point(x=x, y=y)
        result.pose.pose.orientation.z = math.sin(yaw / 2)
        result.pose.pose.orientation.w = math.cos(yaw / 2)
        target = goal.target.point
        result.distance = math.hypot(x - target.x, y - target.y)
        if not outcome:
            self._place(x, y, yaw)
        return outcome

    def _locate_object(self, goal, result, outcome):
        result.tilt_deg = self.tilt
        result.image.data = IMAGE
        if self.tilt < -80.0:
            return 'Nothing found. The Kinect looks straight down, tilt it to about -45 deg first'
        self.located = ''
        found = next((name for name in self.objects
                      if name in goal.prompt.casefold() or goal.prompt.casefold() in name), None)
        if self.nav.position not in [pose[:2] for pose in VIEWPOINTS]:
            return 'No object found, 0 hits. There is no table in the image.'
        if found is None or found == self.held or outcome not in ('', 'no table'):
            return outcome or 'No object found, 0 hits.'
        self.located = found
        result.score, result.hits = 0.87, 1
        result.region.x_offset, result.region.y_offset = 300, 200
        result.region.width, result.region.height = 20, 20
        result.table_found = outcome != 'no table'
        result.position.header.frame_id = 'map'
        point = result.position.point
        point.x, point.y, point.z = self.objects[found]
        result.message = (
            f'Found "{goal.prompt}" with score 0.87, 1 hit(s), 1.10 m from the robot. It stands '
            f'on a surface 0.75 m high. The Kinect is tilted to {self.tilt:.0f} deg')

    def _dock_at_object(self, goal, result, outcome):
        if not self.located:
            return 'No object was located from here.'
        self.folded, self.tilt = True, -90.0
        located, self.located = self.located, ''
        if outcome not in ('', 'gap'):
            return outcome
        self._place(*DOCK)
        self.docked = located
        result.docked = outcome != 'gap'
        result.message = ('Docked at the table: gap 0.5 cm, turned 0.4 deg, the object is 0.40 m '
                          'ahead and 0.02 m to the left')

    def _pick_object(self, goal, result, outcome):
        result.arm_folded = True
        if not self.docked:
            result.failed_stage = 'detect'
            return 'The robot is not docked.'
        if outcome:
            fallen = 'folding' in outcome
            stage = result.failed_stage = 'fold' if fallen else 'grasp'
            return (f'Failed at the stage {stage}: {outcome}. The claw is open, the arm is folded. '
                    + ('Use drive_to_viewpoint, locate_object and dock_at_object again' if fallen
                       else 'pick_object can be repeated from here'))
        self.held = self.docked
        result.claw_position = 0.4
        result.message = 'The claw holds something (position 0.40 rad) and the arm is folded'

    def _open_claw(self, goal, result, outcome):
        if outcome == 'lost':
            self.held = outcome = ''
        if outcome:
            return outcome
        result.was_holding = bool(self.held)
        if self.held:
            self.dropped.append((self.held, self.nav.position))
        self.held = ''
        result.message = 'The claw is open.'

    def _place(self, x, y, yaw):
        self.nav.position, self.nav.yaw = (x, y), yaw
        time.sleep(0.1)  # until TF has it: the real robot is not at a new pose all at once


def main():
    """Navigation and skills as one node, to try the agent without a robot."""
    rclpy.init()
    node = rclpy.create_node('fake_skills')
    nav = FakeNav(node)
    nav.drive_time = 6.0
    FakeSkills(node, nav).duration = 3.0
    try:
        rclpy.spin(node, MultiThreadedExecutor(4))
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
