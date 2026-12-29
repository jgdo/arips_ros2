"""The steps "Detect again" and "First stereo pose" at the table, and their buttons."""

import math
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from test_drive import DriveNode
from test_scara_ik import _FakeLogger, _make_scara
from test_table import BACK_WALL, CUBE, FLOOR, TABLE, Camera

from object_grasping.geometry import object_window, quaternion_to_matrix
from object_grasping.pipeline import GraspPipeline
from object_grasping.ros_interface import (
    RosError, StopRequested, StopToken, elbow_sign_of, tool_down_quaternion)
from object_grasping.segmentation import Segmentation
from object_grasping.table import depth_to_point_image
from object_grasping.ui import MainWindow

K = np.array([[600.0, 0, 640], [0, 600, 360], [0, 0, 1]])
ARM = np.array([0.116, 0, 0])
AT_ROBOT = {'redetect_window': 0.3, 'tool_frame': 'tool0', 'stereo_offset': 0.05,
            'stereo_settle_s': 0.0, 'elbow_joint': 'joint_3', 'pregrasp_yaw': -math.pi / 2}


@pytest.mark.parametrize('position, window', [
    ((0, 0, 0.6), (340, 60, 600, 600)),
    ((0, 0, 1.2), (490, 210, 300, 300)),
    ((0.5, 0, 0.6), (840, 60, 440, 600)),  # cut off at the right side
    ((-0.6, -0.3, 0.6), (0, 0, 340, 360)),
    ((0.65, 0, 0.6), None), ((0, 0.4, 0.6), None), ((0, 0, -0.6), None), ((0, 0, 0), None)])
def test_window_around_the_object(position, window):
    assert object_window(position, K, 0.3, 1280, 720) == window


class TableNode(DriveNode):
    """The cameras see boxes given in the base frame of the start; the arm uses the real IK."""

    def __init__(self):
        super().__init__()
        old = self.p
        self.p = lambda name: AT_ROBOT[name] if name in AT_ROBOT else old(name)
        self.start, self.moved = self.pose, np.zeros(3)
        self.boxes = [FLOOR, TABLE, BACK_WALL]
        self.objects = [CUBE]
        self.kinect = SimpleNamespace(seq=1, latest=self.latest)
        self.wrist = SimpleNamespace(seq=0, latest=lambda: None)
        self.prompts, self.crops, self.joints, self.moves = [], [], None, []
        self.scara, self.tool_error = _make_scara(), 0.0

    def view(self):
        depth, seen = self.color.render(
            [(np.array(low) - self.moved, np.array(high) - self.moved)
             for low, high in self.boxes + self.objects])
        return depth, seen >= len(self.boxes)

    def latest(self):
        image = np.repeat(self.view()[1][..., None], 3, axis=2).astype(np.uint8) * 255
        return SimpleNamespace(image=image, header=SimpleNamespace(frame_id='color', stamp='t1'))

    def grab_depth(self):
        return self.view()[0], SimpleNamespace(frame_id='color', stamp='t1')

    def grab_point_image(self):
        depth, _ = self.depth.render(self.boxes + self.objects)
        return depth_to_point_image(depth, self.depth.K), SimpleNamespace(
            frame_id='depth', stamp='t2')

    def detect_object(self, image, prompt, stop=None):
        self.prompts.append(prompt)
        self.crops.append(image.shape[:2])
        count, labels = cv2.connectedComponents(image[..., 0])
        masks = np.array([labels == i for i in range(1, count)]).reshape(-1, *labels.shape)
        return Segmentation(masks, np.ones(len(masks)), np.zeros((len(masks), 4)))

    def drive_to(self, x, y, yaw, behavior_tree='', stop=None):
        super().drive_to(x, y, yaw, behavior_tree, stop)
        rotation, translation = self.start
        self.moved = (np.array([x, y, 0]) - translation) @ rotation
        c, s = math.cos(yaw), math.sin(yaw)
        self.pose = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), np.array([x, y, 0.0])
        self.color = Camera((640, 360), 90, (0.1, 0.032, 1.5), 90)

    # ---- arm, mounted 0.116 m behind the frame of the drive
    def get_logger(self):
        return _FakeLogger()

    def elbow_sign(self):
        return elbow_sign_of(1.8)

    def tool_pose(self, xyz, yaw):
        return np.array(xyz), yaw

    def compute_ik_branches(self, pose):
        return self.scara.solve_all(
            pose[0] + ARM, quaternion_to_matrix(*tool_down_quaternion(pose[1])))

    def move_joints(self, joints, what, elbow_sign=None, stop=None):
        if self.error == 'wait for stop':
            while True:
                stop.wait(0.01)
        self.joints = joints
        self.moves.append(joints)

    def tool_position(self):
        return self.scara.fk(self.joints)[0] - ARM + (0, 0, self.tool_error)

    def set_claw(self, *args, **kwargs):
        raise AssertionError('no claw action here')

    capture_wrist = trigger_stereo_first = trigger_stereo_second = set_claw


def docked():
    node = TableNode()
    pipeline = GraspPipeline(node)
    image = node.latest().image
    pipeline.detect(image, (0, 0, 640, 360), 'cube')
    pipeline.find_table()
    pipeline.find_dock_pose()
    pipeline.drive_and_dock()
    return node, pipeline


def cube_at(x, y, z=0.75):
    return ((x - .02, y - .02, z), (x + .02, y + .02, z + .04))


def test_finds_the_object_from_above():
    node, pipeline = docked()
    node.objects = [cube_at(1.15, 0.02)]  # moved by 3 and 2 cm meanwhile
    stages = []
    detection = pipeline.detect_again(stage=lambda *args: stages.append(args))
    assert pipeline.detection is detection and node.prompts == ['cube', 'cube']
    # 2 * fx * 0.3 / depth = 2 * 320 * 0.3 / 0.72
    assert node.crops[1] == pytest.approx((267, 267), abs=2)
    [(name, (image, window))] = stages
    assert name == 'window' and window == detection.crop
    true = np.array([1.15, 0.02, 0.79]) - node.moved
    np.testing.assert_allclose(detection.targets.preliminary, true, atol=0.004)
    np.testing.assert_allclose(detection.offset[:2], (0.03, 0.02), atol=0.012)
    assert pipeline.arrived and pipeline.map_table is not None
    assert node.calls[-1] == ('tilt', -math.pi / 2)


def test_the_closest_of_several_objects_counts():
    node, pipeline = docked()
    node.objects = [cube_at(1.12, 0.2), cube_at(1.13, 0.01), cube_at(1.30, 0.0)]
    detection = pipeline.detect_again()
    assert len(detection.masks) == 3
    np.testing.assert_allclose(detection.targets.preliminary[:2] + node.moved[:2], (1.13, 0.01),
                               atol=0.004)
    other = next(i for i in range(3) if i != detection.selected)
    pipeline.select(other)  # by a click; the robot is still at the table
    assert pipeline.arrived and np.linalg.norm(detection.offset) > 0.1


@pytest.mark.parametrize('objects, error', [
    ([], 'No "cube" found'),
    ([cube_at(1.12, 0.5)], 'No "cube" found'),  # outside of the window
    ([cube_at(0.99 - .05, 0, 0.0)], 'm from the stored position|No "cube" found')])  # fell down
def test_failed_detection_can_be_repeated(objects, error):
    node, pipeline = docked()
    node.objects = objects
    for _ in range(2):
        with pytest.raises(RosError, match=error):
            pipeline.detect_again()
        assert pipeline.detection is None and pipeline.arrived
        with pytest.raises(RosError, match='Nothing detected yet'):
            pipeline.move_to_first_stereo_pose()
    node.objects = [CUBE]
    assert pipeline.detect_again().targets is not None


def test_refusals_before_the_detection():
    node, pipeline = docked()
    calls = len(node.calls)
    node.folded = False
    with pytest.raises(RosError, match='Reset arm'):
        pipeline.detect_again()
    node.folded, robot = True, node.robot
    node.robot = robot[0] - 0.5, *robot[1:]
    with pytest.raises(RosError, match='no longer in place'):
        pipeline.detect_again()
    assert len(node.calls) == calls and len(node.prompts) == 1
    node.robot = robot
    node.color = Camera((640, 360), 90, (0.1, 1.5, 1.5), 90)
    with pytest.raises(RosError, match='outside the Kinect image'):
        pipeline.detect_again()
    with pytest.raises(RosError, match='Drive to the table first'):
        GraspPipeline(node).detect_again()


def test_first_stereo_pose_is_the_first_move_of_the_pre_grasp():
    node, pipeline = docked()
    pipeline.detect_again()
    targets = pipeline.detection.targets
    result = pipeline.move_to_first_stereo_pose()  # no camera, stereo service or claw is used
    assert node.moves == [result.plan.first_joints] and result.error < 1e-6
    assert abs(result.plan.offset) == 0.05 and pipeline.wrist is None
    assert result.height == pytest.approx(targets.pre_grasp[2] - targets.preliminary[2])
    with pytest.raises(AssertionError, match='no claw'):  # goes on to the wrist camera
        pipeline.move_to_pregrasp_and_match()
    assert node.moves[1] == node.moves[0]


def test_first_stereo_pose_fails_clearly():
    node, pipeline = docked()
    pipeline.detect_again()
    node.tool_error = 0.02
    with pytest.raises(RosError, match='stopped 20 mm from'):
        pipeline.move_to_first_stereo_pose()
    node.moves.clear()
    pipeline.detect_again()
    pipeline.detection.targets.pre_grasp[0] += 1
    with pytest.raises(RosError, match='No arm motion to the object at x .*unreachable'):
        pipeline.move_to_first_stereo_pose()
    rotation, translation = node.pose
    node.pose = rotation, translation + (0.05, 0, 0)
    with pytest.raises(RosError, match='has moved by 0.05 m'):
        pipeline.move_to_first_stereo_pose()
    stop = StopToken()
    stop.request()
    node.pose = rotation, translation
    with pytest.raises(StopRequested):
        pipeline.move_to_first_stereo_pose(stop=stop)
    assert node.moves == []


def test_out_of_reach_is_not_reported_as_a_height_problem():
    node, pipeline = docked()
    node.objects = [cube_at(1.29, 0)]  # its requested height is above the slider limit too
    pipeline.detect_again()
    with pytest.raises(RosError, match='m from the robot: The pre-grasp pose is unreachable'):
        pipeline.move_to_first_stereo_pose()
    assert node.moves == []


def test_buttons_at_the_table(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    node = TableNode()
    window = MainWindow(node, GraspPipeline(node))
    again, stereo, stop = window.again_button, window.stereo_button, window.stop_button

    def wait(ready=lambda: not window.worker.busy):
        end = time.monotonic() + 5
        while not ready():
            assert time.monotonic() < end, window.status.text()
            QTest.qWait(10)

    def click(button):
        assert button.isEnabled()
        button.click()
        wait()

    def enabled():
        return again.isEnabled(), stereo.isEnabled()

    try:
        wait()
        window.prompt.setText('cube')
        for button in (window.detect_button, window.table_button, window.dock_button):
            click(button)
            assert enabled() == (False, False)
        click(window.drive_button)
        assert enabled() == (True, False)
        window.kinect_view.crop = (5, 5, 50, 50)
        window.prompt.setText('something else')
        cubes, node.objects = node.objects, []
        click(again)
        assert window.status.text() == 'detect again failed: No "cube" found in the crop'
        assert enabled() == (True, False) and window.frozen  # shows the window it searched
        node.objects = cubes
        click(again)
        assert 'from the stored position' in window.status.text()
        assert window.kinect_view.crop == (5, 5, 50, 50)  # still the user's own
        assert enabled() == (True, True) and window.move_button.isEnabled()
        node.error = 'wait for stop'
        stereo.click()
        assert enabled() == (False, False) and stop.isEnabled()
        QTest.qWait(50)
        stop.click()
        wait()
        assert window.status.text() == 'Stopped' and enabled() == (True, False)
        node.error = None
        click(again)
        click(stereo)
        assert window.status.text().startswith('At the first stereo pose | tool0 at (')
        assert enabled() == (True, True)
        window._live()  # also after Reset arm
        assert enabled() == (True, False) and window.pipeline.map_table is not None
        click(window.detect_button)  # starts again from the beginning
        assert enabled() == (False, False) and window.pipeline.map_table is None
    finally:
        node.error = None
        wait()
        window.close()
        app.processEvents()
