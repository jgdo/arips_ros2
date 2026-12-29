"""The step "Find table": pipeline, markers, overlay and buttons, with ray-traced cameras."""

from types import SimpleNamespace

import numpy as np
import pytest
from geometry_msgs.msg import PoseStamped
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from test_table import BACK_WALL, CUBE, FLOOR, TABLE, Camera, search_camera
from visualization_msgs.msg import Marker

from object_grasping.pipeline import GraspPipeline
from object_grasping.ros_interface import GraspNode, RosError
from object_grasping.segmentation import Segmentation
from object_grasping.table import FREE, depth_to_point_image
from object_grasping.ui import MainWindow, draw_table

BOXES = [FLOOR, TABLE, BACK_WALL, CUBE]
PARAMS = {'grasp_model': 'shape_contours', 'base_frame': 'base_link', 'z_percentile': 95.0,
          'pregrasp_offset': 0.1, 'pregrasp_yaw': 0.0}


class FakeNode:
    """Color and depth camera with different views at different places, in their own frames."""

    def __init__(self):
        self.p = PARAMS.__getitem__
        self.color = Camera((640, 360), 90, (0.5, 0.032, 1.4), 45)
        self.depth = Camera((512, 512), 120, (0.5, 0.0, 1.402), 51, circle=True)
        self.color_depth, seen = self.color.render(BOXES)
        self.mask = seen == len(BOXES) - 1
        image = np.zeros((*seen.shape, 3), np.uint8)
        self.kinect = self.wrist = SimpleNamespace(
            seq=1, latest=lambda: SimpleNamespace(image=image))
        self.tables = []
        self.found = True

    def grab_depth(self):
        return self.color_depth, SimpleNamespace(frame_id='color', stamp='t1')

    def grab_point_image(self):
        depth, _ = self.depth.render(BOXES)
        return depth_to_point_image(depth, self.depth.K), SimpleNamespace(
            frame_id='depth', stamp='t2')

    def lookup(self, target, source, stamp):
        assert target == 'base_link' and (source, stamp) in (('color', 't1'), ('depth', 't2'))
        camera = getattr(self, source)
        return camera.R, camera.t

    def camera_matrix(self):
        return self.color.K, self.mask.shape

    def detect_object(self, image, prompt, stop=None):
        masks = self.mask[None] if self.found else np.zeros((0, *self.mask.shape), bool)
        return Segmentation(masks, np.ones(len(masks)), np.zeros((len(masks), 4)))

    def publish_targets(self, *args):
        pass

    def base_in_map(self, stamp=None):
        raise RosError('No transform map -> base_link')

    def publish_table(self, table):
        self.tables.append(table)


def detect(pipeline):
    pipeline.detect(np.zeros((360, 640, 3), np.uint8), (0, 0, 640, 360), 'cube')


def test_table_uses_the_frame_of_the_depth_camera():
    node = FakeNode()
    pipeline = GraspPipeline(node)
    with pytest.raises(RosError, match='Detect an object first'):
        pipeline.find_table()
    detect(pipeline)
    table = pipeline.find_table()
    assert table.height == pytest.approx(0.75, abs=0.003)
    assert table.nearest_edge.distance((1.12, 0)) == pytest.approx(0.12, abs=0.01)
    assert node.tables == [table]
    detect(pipeline)  # a new detection removes the old table
    assert pipeline.table is None and node.tables == [table, None]


def test_overlay_is_drawn_through_the_color_camera():
    node = FakeNode()
    pipeline = GraspPipeline(node)
    detect(pipeline)
    table = pipeline.find_table()
    image, outside = draw_table(np.zeros((360, 640, 3), np.uint8), table, node.color.R,
                                node.color.t, node.color.K)
    assert outside
    pixel = node.color.K @ node.color.R.T @ (np.array([1.0, 0.1, 0.75]) - node.color.t)
    u, v = np.round(pixel[:2] / pixel[2]).astype(int)
    np.testing.assert_array_equal(image[v, u], [0, 255, 0])
    pixel = node.color.K @ node.color.R.T @ (np.array([1.7, 0.1, 0.75]) - node.color.t)
    u, v = np.round(pixel[:2] / pixel[2]).astype(int)
    assert image[v - 2:v + 3, u, 0].max() == 255 and image[v - 2:v + 3, u, 1].max() < 255
    pixel = node.color.K @ node.color.R.T @ (np.array([1.4, 0.1, 0.75]) - node.color.t)
    u, v = np.round(pixel[:2] / pixel[2]).astype(int)
    assert image[v, u, 2] > 50  # table area


def test_markers_replace_the_old_ones():
    node = FakeNode()
    pipeline = GraspPipeline(node)
    detect(pipeline)
    table = pipeline.find_table()
    messages = []
    ros = SimpleNamespace(
        p=node.p, table_pub=SimpleNamespace(publish=messages.append),
        get_clock=lambda: SimpleNamespace(now=Time), _pose=lambda xyz, q: PoseStamped())
    GraspNode.publish_table(ros, table)
    GraspNode.publish_table(ros, None)
    first, cleared = messages
    assert [m.action for m in cleared.markers] == [Marker.DELETEALL]
    assert first.markers[0].action == Marker.DELETEALL
    edges = first.markers[1:]
    assert len(edges) == len(table.edges) and len({m.id for m in edges}) == len(edges)
    for marker, edge in zip(edges, table.edges):
        assert marker.header.frame_id == 'base_link'
        assert (marker.color.g > 0) == (edge.kind == FREE)
        assert (marker.scale.y > 0.02) == (edge is table.nearest_edge)


@pytest.mark.parametrize('distortion, size, error', [
    ([0.0] * 5, (640, 480), None),
    ([0.1] * 5, (640, 480), 'lens distortion'),
    ([0.0] * 5, (320, 240), 'does not fit'),
])
def test_depth_image_source(distortion, size, error):
    camera = search_camera()
    depth, _ = camera.render(BOXES)
    messages = {
        '/info': CameraInfo(width=size[0], height=size[1], d=distortion, k=camera.K.ravel()),
        '/depth': Image(width=640, height=480)}
    params = {'table_source': 'depth', 'table_info_topic': '/info', 'table_depth_topic': '/depth'}
    node = SimpleNamespace(
        p=params.__getitem__, _grab=lambda kind, topic: messages[topic],
        _bridge=SimpleNamespace(imgmsg_to_cv2=lambda msg, desired_encoding: depth))
    if error:
        with pytest.raises(RosError, match=error):
            GraspNode.grab_point_image(node)
    else:
        points, _ = GraspNode.grab_point_image(node)
        np.testing.assert_allclose(points[..., 2], depth, rtol=1e-6)


def test_find_table_button_follows_the_detection(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    node = FakeNode()
    window = MainWindow(node, GraspPipeline(node))

    def click(button):
        assert button.isEnabled()
        button.click()
        wait()

    def wait():
        for _ in range(500):
            if not window.worker.busy:
                return
            QTest.qWait(10)
        assert not window.worker.busy

    try:
        wait()
        assert not window.table_button.isEnabled()
        window.prompt.setText('cube')
        click(window.detect_button)
        click(window.table_button)
        assert window.status.text().startswith('Table 0.750 m high, 1.')
        assert 'from the free edge' in window.status.text()
        assert 'outside this image' in window.status.text()
        assert (window.kinect_view._image == [255, 0, 0]).all(axis=-1).any()  # wall
        assert window.table_button.isEnabled()

        click(window.live_button)
        assert not window.table_button.isEnabled() and node.tables[-1] is None

        click(window.detect_button)
        click(window.table_button)
        window._on_stopped('Stopped')
        assert not window.table_button.isEnabled() and node.tables[-1] is None

        click(window.detect_button)
        node.grab_point_image = lambda: (np.full((9, 9, 3), np.nan), SimpleNamespace(
            frame_id='depth', stamp='t2'))
        click(window.table_button)
        assert window.status.text().startswith('find table failed: Too few depth points')
        node.found = False
        click(window.detect_button)
        assert not window.table_button.isEnabled()
    finally:
        wait()
        window.close()
        app.processEvents()
