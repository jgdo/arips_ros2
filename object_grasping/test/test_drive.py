"""The step "Drive and dock": checks before and after, Nav2 goal handling, stop, and the UI."""

import math
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from rclpy.task import Future
from test_dock_pose import FOOTPRINT, MapNode, choose, mark, turned
from test_find_table import detect

from object_grasping.pipeline import GraspPipeline
from object_grasping.ros_interface import GraspNode, RosError, StopRequested, StopToken
from object_grasping.ui import MainWindow


class NavigationInterface:
    """Run the real drive methods against controlled action futures."""

    drive_to = GraspNode.drive_to
    _wait = staticmethod(GraspNode._wait)
    _cancel_late_goal = GraspNode._cancel_late_goal
    _wait_until_still = GraspNode._wait_until_still

    def __init__(self):
        self.p = {'map_frame': 'map', 'odom_frame': 'odom', 'server_wait_timeout_s': 0.02,
                  'drive_timeout_s': 0.1, 'navigate_action': '/navigate_to_pose'}.__getitem__
        self._navigate_client = Mock()
        self.response, self.result = Future(), Future()
        self.handle = Mock(accepted=True)
        self.handle.get_result_async.return_value = self.result
        self._navigate_client.send_goal_async.return_value = self.response
        self.robot_pose = lambda frame: (0.0, 0.0, 0.0)

    def _pose(self, xyz, quaternion):
        pose = PoseStamped()
        pose.pose.position.x, pose.pose.position.y, _ = xyz
        pose.pose.orientation.z, pose.pose.orientation.w = quaternion[2:]
        return pose

    def finish(self, status, message='', code=0):
        self.response.set_result(self.handle)
        self.result.set_result(SimpleNamespace(
            status=status, result=SimpleNamespace(error_msg=message, error_code=code)))


@pytest.mark.parametrize('tree', ['NavigateAndDock', ''])
def test_goal_is_in_the_map(tree):
    node = NavigationInterface()
    node.finish(GoalStatus.STATUS_SUCCEEDED)
    node.drive_to(1.0, 2.0, math.pi / 2, tree)
    goal = node._navigate_client.send_goal_async.call_args.args[0]
    assert goal.behavior_tree == tree and goal.pose.header.frame_id == 'map'
    assert (goal.pose.pose.position.x, goal.pose.pose.position.y) == (1.0, 2.0)
    assert goal.pose.pose.orientation.z == pytest.approx(math.sqrt(0.5))


@pytest.mark.parametrize('status, message, code, error', [
    (GoalStatus.STATUS_ABORTED, 'no path', 7, 'failed: no path'),
    (GoalStatus.STATUS_ABORTED, '', 7, 'error code 7'),
    (GoalStatus.STATUS_ABORTED, '', 0, 'gave no reason'),
    (GoalStatus.STATUS_CANCELED, '', 0, 'canceled by another'),
])
def test_failed_navigation(status, message, code, error):
    node = NavigationInterface()
    node.finish(status, message, code)
    with pytest.raises(RosError, match=error):
        node.drive_to(1, 2, 0)


def test_no_navigation_and_rejected_goal():
    node = NavigationInterface()
    node._navigate_client.wait_for_server.return_value = False
    with pytest.raises(RosError, match='Is the navigation running'):
        node.drive_to(1, 2, 0)
    node._navigate_client.send_goal_async.assert_not_called()
    node = NavigationInterface()
    node.handle.accepted = False
    node.response.set_result(node.handle)
    with pytest.raises(RosError, match='rejected'):
        node.drive_to(1, 2, 0)


@pytest.mark.parametrize('confirmed', [True, False])
def test_stop_cancels_the_drive(confirmed):
    node, stop = NavigationInterface(), StopToken()
    node.response.set_result(node.handle)
    if confirmed:
        node.handle.cancel_goal_async.side_effect = lambda: node.result.set_result(
            SimpleNamespace(status=GoalStatus.STATUS_CANCELED))
    threading.Timer(0.03, stop.request).start()
    with pytest.raises(StopRequested, match='^Stopped$' if confirmed else 'unconfirmed'):
        node.drive_to(1, 2, 0, stop=stop)
    node.handle.cancel_goal_async.assert_called_once_with()


def test_stop_waits_until_the_robot_stands_still(monkeypatch):
    node, stop = NavigationInterface(), StopToken()
    node.response.set_result(node.handle)
    node.handle.cancel_goal_async.side_effect = lambda: node.result.set_result(
        SimpleNamespace(status=GoalStatus.STATUS_CANCELED))
    stop_time = time.monotonic() + 0.2
    node.robot_pose = lambda frame: (min(time.monotonic(), stop_time), 0.0, 0.0)
    threading.Timer(0.01, stop.request).start()
    with pytest.raises(StopRequested, match='^Stopped$'):
        node.drive_to(1, 2, 0, stop=stop)
    assert time.monotonic() > stop_time + 0.25
    node.robot_pose = lambda frame: (time.monotonic(), 0.0, 0.0)
    with pytest.raises(RosError, match='still moving'):
        node._wait_until_still(timeout=0.2)


@pytest.mark.parametrize('stopped', [True, False])
def test_late_goal_is_canceled(stopped):
    node, stop = NavigationInterface(), StopToken()
    if stopped:
        node._navigate_client.send_goal_async.side_effect = lambda goal: (
            threading.Timer(0.005, stop.request).start(), node.response)[1]
    with pytest.raises(StopRequested if stopped else RosError, match='goal state unknown'):
        node.drive_to(1, 2, 0, stop=stop)
    node.response.set_result(node.handle)
    node.handle.cancel_goal_async.assert_called_once_with()


def test_timeout_and_lost_navigation_cancel_the_drive():
    node = NavigationInterface()
    node.response.set_result(node.handle)
    with pytest.raises(RosError, match='Timed out driving.*unconfirmed'):
        node.drive_to(1, 2, 0)
    node.handle.cancel_goal_async.assert_called_once_with()
    with pytest.raises(RosError, match='Lost the action server while driving'):
        GraspNode._wait(Future(), 1.0, 'driving', alive=lambda: False, lost_timeout=0.02)


@pytest.mark.parametrize('joints, error', [
    ({'joint_slider': 0.80}, None), ({'joint_slider': 0.86}, None), ({'joint_slider': 0.4}, None),
    ({'joint_2': -1.70}, None), ({'joint_2': -1.5}, 'joint_2 is at -86 instead of -100 deg'),
    ({'joint_4': 0.0}, 'joint_4.*Reset arm')])
def test_arm_must_be_folded(joints, error):
    folded = {'joint_2': -1.7424, 'joint_3': 1.8494, 'joint_4': -1.4444, 'joint_slider': 0.81}
    params = {'reset_state': 'folded', 'slider_joint': 'joint_slider', 'folded_tolerance': 0.1}
    node = SimpleNamespace(p=params.__getitem__, _srdf_states={'folded': ('arm', folded)},
                           current_arm_joints=lambda: {**folded, **joints})
    if error:
        with pytest.raises(RosError, match=error):
            GraspNode.check_arm_folded(node)
    else:
        GraspNode.check_arm_folded(node)


@pytest.mark.parametrize('distance, back, left, turn, problem', [
    (0.12, 0, 0, 0, ''), (0.12, 0.028, 0, 0, ''), (0.12, 0.035, 0, 0, 'not docked'),
    (0.12, 0.30, 0, 0, 'not docked'), (0.12, 0, 0, 4, 'turned by 4.0 deg'),
    (0.12, 0, 0.14, 0, '0.140 m beside'),
    (0.02, 0, 0, 0, ''), (0.02, 0.07, 0, 0, ''), (0.02, 0.09, 0, 0, '0.210 m in front'),
    (0.02, -0.08, 0, 0, '0.040 m in front'), (0.02, 0, -0.14, 0, 'beside')])
def test_arrival(distance, back, left, turn, problem):
    dock = choose((1 + distance, 0.1))
    position = np.array([1 + distance, 0.1, 0.77])
    arrival = dock.arrival(dock.x - back, dock.y + left, dock.yaw + math.radians(turn),
                           FOOTPRINT, position)
    assert arrival.gap == pytest.approx(dock.gap + back, abs=0.007)
    if not turn:
        assert arrival.left == pytest.approx(-left)
        assert arrival.ahead == pytest.approx(0.12 + back)
    text = dock.arrival_problem(arrival)
    assert problem in text and bool(problem) == bool(text)


class DriveNode(MapNode):
    """The drive ends where the test says; everything before is recorded in calls."""

    def __init__(self):
        super().__init__()
        old = self.p
        params = {'docked_tilt': -math.pi / 2, 'dock_behavior_tree': 'NavigateAndDock',
                  'map_frame': 'map'}
        self.p = lambda name: params[name] if name in params else old(name)
        self.calls, self.offset, self.error, self.folded = [], 0.0, None, True

    def check_arm_folded(self):
        if not self.folded:
            raise RosError('The arm is not folded. Press "Reset arm" first')

    def tilt_kinect(self, tilt, stop=None):
        self.calls.append(('tilt', tilt))
        if self.error == 'tilt':
            raise RosError('The Kinect did not reach -90 deg')

    def drive_to(self, x, y, yaw, behavior_tree='', stop=None):
        self.calls.append(('drive', behavior_tree))
        if self.error == 'wait for stop':
            while True:
                stop.wait(0.01)
        if self.error == 'drive':
            raise RosError('The navigation failed: no path')
        self.robot = (x - self.offset * math.cos(yaw), y - self.offset * math.sin(yaw), yaw)

    def robot_pose(self, frame):
        return self.robot


def ready():
    node = DriveNode()
    pipeline = GraspPipeline(node)
    detect(pipeline)
    pipeline.find_table()
    pipeline.find_dock_pose()
    return node, pipeline


def test_drive_keeps_only_the_map():
    node, pipeline = ready()
    dock, table = pipeline.dock, pipeline.map_table
    arrival = pipeline.drive_and_dock()
    assert node.calls == [('tilt', -math.pi / 2), ('drive', 'NavigateAndDock')]
    assert arrival.gap == pytest.approx(0, abs=1e-6) and pipeline.arrived
    assert pipeline.dock is dock and pipeline.map_table is table
    assert pipeline.detection is pipeline.table is None
    with pytest.raises(RosError, match='Nothing detected yet'):
        pipeline.move_to_pregrasp_and_match()
    pipeline.clear_table()
    assert pipeline.map_table is None and not pipeline.arrived
    assert node.tables[-1] == (None, None)


def test_stand_off_uses_the_normal_tree():
    node, pipeline = ready()
    rotation, _ = node.pose
    pipeline.map_table.object_position -= rotation @ (0.10, 0, 0)
    assert not pipeline.find_dock_pose().docked
    assert pipeline.drive_and_dock().ahead == pytest.approx(0.12)
    assert node.calls[-1] == ('drive', '')


def test_nothing_moves_when_a_check_fails():
    node, pipeline = ready()
    node.folded = False
    with pytest.raises(RosError, match='Reset arm'):
        pipeline.drive_and_dock()
    node.folded = True
    pose, node.pose = node.pose, turned(0.5, (-1, 0.6, 0))
    with pytest.raises(RosError, match='has moved by 0.10 m'):
        pipeline.drive_and_dock()
    node.pose = pose
    mark(node.costmap, pipeline.dock.x, pipeline.dock.y)
    with pytest.raises(RosError, match='no longer free: obstacle'):
        pipeline.drive_and_dock()
    assert node.calls == []
    node.costmap.cost[:] = 0
    node.error = 'tilt'
    with pytest.raises(RosError, match='did not reach'):
        pipeline.drive_and_dock()
    assert [name for name, _ in node.calls] == ['tilt']
    assert pipeline.dock is not None and pipeline.detection is not None  # try again
    with pytest.raises(RosError, match='Choose the dock pose first'):
        GraspPipeline(node).drive_and_dock()


@pytest.mark.parametrize('error, offset, message', [
    ('drive', 0, 'no path'), (None, 0.2, 'reported success.*0.200 m from the edge')])
def test_failed_drive_clears_everything(error, offset, message):
    node, pipeline = ready()
    node.error, node.offset = error, offset
    with pytest.raises(RosError, match=message):
        pipeline.drive_and_dock()
    assert pipeline.dock is pipeline.map_table is pipeline.detection is None
    assert not pipeline.arrived and node.tables[-1] == (None, None)


def test_drive_in_the_ui(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    node = DriveNode()
    window = MainWindow(node, GraspPipeline(node))
    steps = (window.table_button, window.dock_button, window.drive_button)

    def wait(ready=lambda: not window.worker.busy):
        for _ in range(500):
            if ready():
                return
            QTest.qWait(10)
        raise AssertionError(window.status.text())

    def choose_pose():
        for button in (window.detect_button, window.table_button, window.dock_button):
            assert button.isEnabled() and not window.drive_button.isEnabled()
            button.click()
            wait()

    try:
        wait()
        window.prompt.setText('cube')
        choose_pose()
        node.folded = False
        window.drive_button.click()
        wait()
        assert window.status.text().startswith('drive failed: The arm is not folded')
        assert window.frozen and all(button.isEnabled() for button in steps)
        node.folded = True
        window.drive_button.click()
        assert not window.frozen and window.stop_button.isEnabled()
        wait()
        assert window.status.text().startswith('Docked | gap ')
        assert not any(b.isEnabled() for b in (*steps, window.move_button, window.stop_button))
        assert window.pipeline.arrived and not window.frozen

        window._live()
        node.error = 'wait for stop'
        choose_pose()
        window.drive_button.click()
        wait(lambda: node.calls[-1][0] == 'drive' and len(node.calls) == 4)
        window.stop_button.click()
        wait()
        assert window.status.text() == 'Stopped' and window.pipeline.map_table is None
        assert not any(button.isEnabled() for button in steps)

        choose_pose()
        window.drive_button.click()
        wait(lambda: len(node.calls) == 6)
        assert window.worker.shutdown()  # closing the window stops the drive
    finally:
        node.error = None
        wait()
        window.close()
        app.processEvents()
