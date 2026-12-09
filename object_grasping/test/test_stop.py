import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from action_msgs.msg import GoalStatus
from moveit_msgs.msg import Constraints
from rclpy.task import Future

from object_grasping.ros_interface import GraspNode, RosError, StopRequested, StopToken


class MotionInterface:
    """Run the real command methods against controlled action futures and a fake claw."""

    move = GraspNode._move
    set_claw = GraspNode.set_claw
    _wait = staticmethod(GraspNode._wait)
    _cancel_late_goal = GraspNode._cancel_late_goal

    def __init__(self):
        self.p = {
            'server_wait_timeout_s': 0.02,
            'execution_timeout_s': 0.1,
            'planning_attempts': 1,
            'planning_time_s': 1.0,
            'max_velocity_scaling': 0.5,
            'max_acceleration_scaling': 0.5,
            'claw_timeout_s': 0.1,
        }.__getitem__
        self._move_client = Mock()
        self.claw_pub = Mock()
        self.claw_pub.get_subscription_count.return_value = 1
        self._claw = (0.25, time.monotonic())
        self.goal_response = Future()
        self.goal_result = Future()
        self.handle = Mock(accepted=True)
        self.handle.get_result_async.return_value = self.goal_result
        self._move_client.send_goal_async.return_value = self.goal_response


@pytest.mark.parametrize('before_acceptance', [False, True])
@pytest.mark.parametrize('confirm_cancel', [False, True])
def test_stop_cancels_the_accepted_moveit_goal(before_acceptance, confirm_cancel):
    node = MotionInterface()
    stop = StopToken()

    def result():
        if not before_acceptance:
            stop.request()
        return node.goal_result

    def cancel():
        if confirm_cancel:
            node.goal_result.set_result(SimpleNamespace(status=GoalStatus.STATUS_CANCELED))

    if before_acceptance:
        # Model a Stop arriving after send_goal_async, while the response is pending.
        def wait_for_goal(future, *args, **kwargs):
            if future is node.goal_response:
                stop.request()
                future.set_result(node.handle)
            GraspNode._wait(future, *args, **kwargs)

        node._wait = wait_for_goal
    else:
        node.goal_response.set_result(node.handle)
    node.handle.get_result_async.side_effect = result
    node.handle.cancel_goal_async.side_effect = cancel
    with pytest.raises(StopRequested, match='^Stopped$' if confirm_cancel else 'stop unconfirmed'):
        node.move('arm', Constraints(), 'test pose', stop=stop)
    node.handle.cancel_goal_async.assert_called_once_with()


def test_timed_out_goal_is_canceled_if_it_is_later_accepted():
    node = MotionInterface()
    with pytest.raises(RosError, match='goal state unknown'):
        node.move('arm', Constraints(), 'test pose')
    node.goal_response.set_result(node.handle)
    node.handle.cancel_goal_async.assert_called_once_with()


def test_stop_before_dispatch_does_not_send_commands():
    node = MotionInterface()
    stop = StopToken()
    stop.request()
    with pytest.raises(StopRequested, match='^Stopped$'):
        node.move('arm', Constraints(), 'test pose', stop=stop)
    with pytest.raises(StopRequested, match='^Stopped$'):
        node.set_claw(0.0, stop=stop)
    node._move_client.send_goal_async.assert_not_called()
    node.claw_pub.publish.assert_not_called()


@pytest.mark.parametrize('fresh', [True, False])
def test_stop_commands_the_claw_to_hold_its_measured_position(monkeypatch, fresh):
    node = MotionInterface()
    if not fresh:
        node._claw = (0.25, time.monotonic() - 2.0)
    stop = StopToken()
    monkeypatch.setattr(time, 'sleep', lambda delay: stop.request())
    with pytest.raises(StopRequested, match='^Stopped$' if fresh else 'stop unconfirmed'):
        node.set_claw(0.0, stop=stop)
    commands = [entry.args[0].data[0] for entry in node.claw_pub.publish.call_args_list]
    assert commands == ([0.0, 0.25] if fresh else [0.0])
