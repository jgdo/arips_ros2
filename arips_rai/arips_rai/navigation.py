"""Drives to a pose with Nav2 and can be stopped from any thread."""

import math

from action_msgs.msg import GoalStatus
from arips_semantic_map_msgs.msg import Location
from nav2_msgs.action import NavigateToPose

from arips_rai.actions import ActionFailed, ActionGroup, BlockingAction

ACTION_NAME = '/navigate_to_pose'


class Navigator:
    """Sends one NavigateToPose goal at a time. For stop() see ActionGroup."""

    def __init__(self, node, group: ActionGroup | None = None, **timeouts):
        self._node = node
        self.group = group or ActionGroup()
        self._action = BlockingAction(
            node, self.group, NavigateToPose, ACTION_NAME, 'the navigation',
            'the navigation (Nav2) is not running', **timeouts)

    def start_run(self) -> None:
        self.group.start_run()

    def stop(self) -> None:
        self.group.stop()

    def drive_to(self, location: Location) -> tuple[bool, str]:
        """Block until the robot arrived or the drive failed. Return success and a reason."""
        return self.drive_to_pose(
            location.position.x, location.position.y, math.radians(location.yaw_deg))

    def drive_to_pose(self, x: float, y: float, yaw: float) -> tuple[bool, str]:
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self._node.get_clock().now().to_msg()
        goal.pose.pose.position.x = x
        goal.pose.pose.position.y = y
        goal.pose.pose.orientation.z = math.sin(yaw / 2)
        goal.pose.pose.orientation.w = math.cos(yaw / 2)
        try:
            status, result = self._action.run(goal)
        except ActionFailed as error:
            return False, str(error)
        if status == GoalStatus.STATUS_SUCCEEDED:
            return True, ''
        if self.group.stop_reason:
            return False, self.group.stop_reason
        if status == GoalStatus.STATUS_CANCELED:
            return False, 'the drive was cancelled'
        if result.error_msg:
            return False, f'the navigation failed: {result.error_msg}'
        if result.error_code:
            return False, f'the navigation failed with error code {result.error_code}'
        # E.g. a door that could not be opened: the behavior tree reports no reason for that
        return False, 'the navigation gave up without a reason, maybe a door did not open'
