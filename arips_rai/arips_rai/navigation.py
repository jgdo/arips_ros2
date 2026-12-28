"""Drives to a pose with Nav2 and can be stopped from any thread."""

import math
import threading
import time

from action_msgs.msg import GoalStatus
from action_msgs.srv import CancelGoal
from arips_semantic_map_msgs.msg import Location
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient

ACTION_NAME = '/navigate_to_pose'


class Navigator:
    """Sends one NavigateToPose goal at a time.

    stop() cancels the current goal and refuses new ones until start_run() is called for the
    next user command, so the language model cannot simply drive on after a stop.
    """

    def __init__(self, node, server_timeout: float = 5.0, lost_timeout: float = 15.0):
        self._node = node
        self._server_timeout = server_timeout
        self._lost_timeout = lost_timeout
        self._client = ActionClient(node, NavigateToPose, ACTION_NAME)
        self._cancel_client = node.create_client(
            CancelGoal, ACTION_NAME + '/_action/cancel_goal')
        self._stopped = threading.Event()
        self._busy = threading.Lock()

    def start_run(self) -> None:
        self._stopped.clear()

    @property
    def stopped(self) -> bool:
        return self._stopped.is_set()

    def stop(self) -> None:
        """Cancel every NavigateToPose goal, also those of other clients. Does not block."""
        self._stopped.set()
        # An empty goal id and stamp cancel all goals of the action server.
        self._cancel_client.call_async(CancelGoal.Request())

    def drive_to(self, location: Location) -> tuple[bool, str]:
        """Block until the robot arrived or the drive failed. Return success and a reason."""
        if not self._busy.acquire(blocking=False):
            return False, 'the robot is already driving'
        try:
            return self._drive_to(location)
        finally:
            self._busy.release()

    def _drive_to(self, location: Location) -> tuple[bool, str]:
        if self.stopped:
            return False, 'the user stopped the robot'
        if not self._client.wait_for_server(timeout_sec=self._server_timeout):
            return False, 'the navigation (Nav2) is not running'

        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self._node.get_clock().now().to_msg()
        goal.pose.pose.position.x = location.position.x
        goal.pose.pose.position.y = location.position.y
        yaw = math.radians(location.yaw_deg)
        goal.pose.pose.orientation.z = math.sin(yaw / 2)
        goal.pose.pose.orientation.w = math.cos(yaw / 2)

        goal_future = self._client.send_goal_async(goal)
        # A stop may come before the goal is accepted; then its cancel request was too early.
        goal_future.add_done_callback(self._cancel_if_stopped)
        if not self._wait(goal_future):
            # The goal may still be accepted later. Make sure it does not drive then.
            self.stop()
            return False, 'the navigation did not answer'
        goal_handle = goal_future.result()
        if not goal_handle.accepted:
            return False, 'the navigation rejected the goal'

        result_future = goal_handle.get_result_async()
        if not self._wait(result_future):
            self.stop()
            return False, 'the connection to the navigation was lost'
        response = result_future.result()
        if response.status == GoalStatus.STATUS_SUCCEEDED:
            return True, ''
        if self.stopped:
            return False, 'the user stopped the robot'
        if response.status == GoalStatus.STATUS_CANCELED:
            return False, 'the drive was cancelled'
        result = response.result
        if result.error_msg:
            return False, f'the navigation failed: {result.error_msg}'
        if result.error_code:
            return False, f'the navigation failed with error code {result.error_code}'
        # E.g. a door that could not be opened: the behavior tree reports no reason for that
        return False, 'the navigation gave up without a reason, maybe a door did not open'

    def _cancel_if_stopped(self, goal_future) -> None:
        goal_handle = goal_future.result()
        if self.stopped and goal_handle is not None and goal_handle.accepted:
            goal_handle.cancel_goal_async()

    def _wait(self, future) -> bool:
        """Wait for the future. Give up only if the action server stays away."""
        done = threading.Event()
        future.add_done_callback(lambda _: done.set())
        last_seen = time.monotonic()
        while not done.wait(0.2):
            if self._client.server_is_ready():
                last_seen = time.monotonic()
            elif time.monotonic() - last_seen > self._lost_timeout:
                return False
        return True
