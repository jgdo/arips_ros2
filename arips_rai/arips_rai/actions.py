"""Blocking calls of ROS actions that can be stopped from any thread."""

import threading
import time

from action_msgs.srv import CancelGoal
from rclpy.action import ActionClient

USER_STOP = 'the user stopped the robot'


class ActionFailed(Exception):
    """The text is the reason. ran: the server may have done something."""

    def __init__(self, reason: str, ran: bool = False):
        super().__init__(reason)
        self.ran = ran


class ActionGroup:
    """The actions of the robot: one runs at a time, and all are stopped together.

    After stop(), new goals are refused until start_run() is called for the next user command,
    so the language model cannot simply go on after a stop.
    """

    def __init__(self):
        self.busy = threading.Lock()
        self._actions: list[BlockingAction] = []
        self._stop_reason = ''

    def add(self, action: 'BlockingAction') -> None:
        self._actions.append(action)

    def start_run(self, timeout: float = 1.0) -> None:
        """Allow goals again. Wait until the servers have handled an earlier stop.

        A cancel request has no goal id, so a late one would cancel the first new goal.
        """
        self._stop_reason = ''
        deadline = time.monotonic() + timeout
        for action in self._actions:
            while action.cancelling and time.monotonic() < deadline:
                time.sleep(0.005)

    @property
    def stop_reason(self) -> str:
        """Empty unless stopped."""
        return self._stop_reason

    def stop(self, reason: str = USER_STOP) -> None:
        """Cancel all goals of all actions, also those of other clients. Does not block."""
        self._stop_reason = reason
        for action in self._actions:
            action.cancel_all()


class BlockingAction:
    def __init__(self, node, group: ActionGroup, action_type, name: str, server: str,
                 missing: str, server_timeout: float = 5.0, lost_timeout: float = 15.0,
                 answer_timeout: float = 60.0):
        """server names the server in reasons, missing is the reason if it does not run."""
        self._group = group
        self._server = server
        self._missing = missing
        self._server_timeout = server_timeout
        self._lost_timeout = lost_timeout
        self._answer_timeout = answer_timeout
        self._client = ActionClient(node, action_type, name)
        self._cancel_client = node.create_client(CancelGoal, name + '/_action/cancel_goal')
        self._cancel_future = None
        group.add(self)

    def cancel_all(self) -> None:
        # An empty goal id and stamp cancel all goals of the action server.
        self._cancel_future = self._cancel_client.call_async(CancelGoal.Request())

    @property
    def cancelling(self) -> bool:
        """Whether a running server has not answered the last cancel request yet."""
        return (self._cancel_future is not None and not self._cancel_future.done()
                and self._cancel_client.service_is_ready())

    def run(self, goal):
        """Block until the goal has ended. Return status and result, or raise ActionFailed."""
        if not self._group.busy.acquire(blocking=False):
            raise ActionFailed('the robot is still busy with another action')
        try:
            return self._run(goal)
        finally:
            self._group.busy.release()

    def _run(self, goal):
        self._check_stopped()
        if not self._client.wait_for_server(timeout_sec=self._server_timeout):
            raise ActionFailed(self._missing)
        self._check_stopped()
        goal_future = self._client.send_goal_async(goal)
        # A stop may come before the goal is accepted; then its cancel request was too early.
        goal_future.add_done_callback(self._cancel_if_stopped)
        if not self._wait(goal_future, answer=True):
            # The goal may still be accepted later. Make sure nothing moves then.
            self._give_up(f'{self._server} did not answer')
        goal_handle = goal_future.result()
        if not goal_handle.accepted:
            raise ActionFailed(f'{self._server} rejected the goal')
        result_future = goal_handle.get_result_async()
        if not self._wait(result_future):
            self._give_up(f'the connection to {self._server} was lost')
        response = result_future.result()
        return response.status, response.result

    def _check_stopped(self) -> None:
        if self._group.stop_reason:
            raise ActionFailed(self._group.stop_reason)

    def _give_up(self, reason: str) -> None:
        if not self._group.stop_reason:
            self._group.stop(reason)
        raise ActionFailed(reason, ran=True)

    def _cancel_if_stopped(self, goal_future) -> None:
        goal_handle = goal_future.result()
        if self._group.stop_reason and goal_handle is not None and goal_handle.accepted:
            goal_handle.cancel_goal_async()

    def _wait(self, future, answer: bool = False) -> bool:
        """Wait for the future. Give up if the action server stays away, or does not answer.

        A result may take long, but a goal (answer) and a stop are answered soon. The answer can get
        lost although the server is there, and the agent would wait for it forever.
        """
        done = threading.Event()
        future.add_done_callback(lambda _: done.set())
        last_seen = asked = time.monotonic()
        while not done.wait(0.2):
            if not answer and not self._group.stop_reason:
                asked = time.monotonic()
            elif time.monotonic() - asked > self._answer_timeout:
                return False
            if self._client.server_is_ready():
                last_seen = time.monotonic()
            elif time.monotonic() - last_seen > self._lost_timeout:
                return False
        return True
