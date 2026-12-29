"""Robot pose at a table edge: geometry, reach, obstacles, and the step in pipeline and UI."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from test_find_table import FakeNode, detect
from test_table import BACK_WALL, FLOOR, TABLE, search_camera, solve

from object_grasping.pipeline import GraspPipeline
from object_grasping.ros_interface import GraspNode, RosError
from object_grasping.table import (
    BLOCKED, FREE, LETHAL, NO_INFORMATION, UNKNOWN, Costmap, Edge, Plane, Table, TableError,
    choose_dock_pose, dock_pose)
from object_grasping.ui import MainWindow

FOOTPRINT = np.array([[.094, -.087], [.094, .087], [-.029, .210], [-.203, .210],
                      [-.326, .087], [-.326, -.087], [-.203, -.210], [-.029, -.210]])
LIMITS = {'dock_min_distance': 0.08, 'standoff_distance': 0.12, 'max_distance': 0.20}


def table_with(position, kinds=(FREE, BLOCKED, BLOCKED, FREE)):
    """Table with x 1..1.7 and y -0.8..0.6; kinds of the front, right, back and left side."""
    corners = np.array([[1, .6, .75], [1, -.8, .75], [1.7, -.8, .75], [1.7, .6, .75]])
    normals = np.array([[-1, 0], [0, -1], [1, 0], [0, 1]])
    edges = [Edge(kind, corners[i], corners[(i + 1) % 4], normals[i])
             for i, kind in enumerate(kinds)]
    return Table(Plane(0, 0, .75), .75, corners, edges, np.array([*position, .77]))


def free_map():
    return Costmap(np.full((120, 120), 100, np.uint8), 0.05, (-3.0, -3.0))  # inflated only


def mark(costmap, x, y, value=LETHAL):
    col, row = np.floor((np.array((x, y)) - costmap.origin) / costmap.resolution).astype(int)
    costmap.cost[row, col] = value


def choose(position, costmap=None, **kwargs):
    return choose_dock_pose(table_with(position, **kwargs), FOOTPRINT, costmap or free_map(),
                            **LIMITS)


def test_front_at_the_edge_in_front_of_the_object():
    pose = choose((1.12, 0.1))
    assert (pose.x, pose.y, pose.yaw) == pytest.approx((1 - .094, 0.1, 0))
    assert pose.docked and pose.gap == 0 and pose.distance == pytest.approx(0.12)
    assert pose.left == pytest.approx(0) and pose.rejected == []


@pytest.mark.parametrize('distance, docked', [
    (0.20, True), (0.081, True), (0.0801, True), (0.0799, False), (0.05, False), (0.02, False),
    (0.0, False), (-0.02, False)])
def test_an_object_close_to_the_edge_needs_a_gap(distance, docked):
    pose = choose((1 + distance, 0.1))
    assert pose.docked == docked and pose.distance == pytest.approx(distance)
    robot_front = pose.x + .094
    assert robot_front == pytest.approx(1 if docked else 1 + distance - 0.12)
    assert pose.gap == pytest.approx(1 - robot_front)
    assert docked or pose.gap > 0.04
    # The gap is one more line
    assert len(pose.lines(FOOTPRINT)) == len(FOOTPRINT) + 3 + (not docked)


@pytest.mark.parametrize('y, shift', [(0.55, 0.067), (-0.75, -0.067), (0.3, 0)])
def test_the_flat_front_stays_at_the_edge_near_a_corner(y, shift):
    pose = choose((1.12, y), kinds=(FREE, BLOCKED, BLOCKED, BLOCKED))
    assert pose.left == pytest.approx(shift)
    assert -0.8 + .117 <= pose.y + 1e-9 and pose.y <= 0.6 - .117 + 1e-9


@pytest.mark.parametrize('distance', [0.12, 0.02])
@pytest.mark.parametrize('y, left', [
    (0.1, -0.045), (0.46, -0.023), (0.5, 0.017), (0.55, 0.067), (-0.75, -0.067), (-0.7, -0.045)])
def test_the_object_is_preferred_on_the_right_side(distance, y, left):
    table = table_with((1 + distance, y), kinds=(FREE, BLOCKED, BLOCKED, BLOCKED))
    costmap = Costmap(np.zeros((400, 400), np.uint8), 0.05, (-10.0, -10.0))
    # The sides are those of the robot in any frame
    for case in (table, table.transformed(*turned(2.0, (0.4, -0.3, 0)))):
        pose = choose_dock_pose(case, FOOTPRINT, costmap, **LIMITS, lateral_offset=-0.045)
        assert pose.left == pytest.approx(left, abs=1e-6)
        arrival = pose.arrival(pose.x, pose.y, pose.yaw, FOOTPRINT, case.object_position)
        assert arrival.left == pytest.approx(left, abs=1e-6)
        assert not pose.arrival_problem(arrival)


@pytest.mark.parametrize('beside, left', [
    (0.27, -0.045), (0.24, -0.0225), (0.22, 0), (0.19, None)])
def test_an_obstacle_reduces_the_offset(beside, left):
    """The robot is 0.21 m wide to each side; the obstacle is this far to the left of the
    object."""
    costmap = Costmap(np.zeros((1000, 1000), np.uint8), 0.01, (-5.0, -5.0))
    mark(costmap, 0.755, 0.1 + beside + 0.0025)
    table = table_with((1.12, 0.1), kinds=(FREE, BLOCKED, BLOCKED, BLOCKED))
    if left is None:
        with pytest.raises(TableError, match='obstacle'):
            choose_dock_pose(table, FOOTPRINT, costmap, **LIMITS, lateral_offset=-0.045)
        return
    pose = choose_dock_pose(table, FOOTPRINT, costmap, **LIMITS, lateral_offset=-0.045)
    assert pose.left == pytest.approx(left, abs=1e-6) and pose.rejected == []


def test_closest_edge_wins_and_others_are_explained():
    assert choose((1.12, 0.50)).yaw == pytest.approx(-math.pi / 2)
    pose = choose((1.12, 0.50), kinds=(FREE, BLOCKED, BLOCKED, UNKNOWN))
    assert pose.yaw == pytest.approx(0)
    costmap = free_map()
    mark(costmap, 1.12, 0.9)
    pose = choose((1.12, 0.50), costmap)
    assert pose.yaw == pytest.approx(0)
    assert len(pose.rejected) == 1 and 'obstacle before it' in pose.rejected[0]


@pytest.mark.parametrize('gap, y, shift', [
    ((0.17, 0.03), 0.1, 0), ((0.17, 0.03), 0.55, 0.067), ((0.17, 0.03), -0.3, 0),
    ((0.35, -0.15), 0.1, 0.133)])
def test_the_object_may_interrupt_the_edge(gap, y, shift):
    table = table_with((1.03, y), kinds=(FREE, BLOCKED, BLOCKED, BLOCKED))
    front = table.edges.pop(0)
    middle = [np.array([1, value, .75]) for value in gap]
    table.edges += [Edge(FREE, front.start, middle[0], front.normal),
                    Edge(FREE, middle[1], front.end, front.normal)]
    if shift > 0.12:  # too wide, there may be something else
        with pytest.raises(TableError, match='beside the object'):
            choose_dock_pose(table, FOOTPRINT, free_map(), **LIMITS)
    else:
        pose = choose_dock_pose(table, FOOTPRINT, free_map(), **LIMITS)
        assert abs(pose.left) == pytest.approx(shift, abs=1e-6)


@pytest.mark.parametrize('y', [0.0, 0.3])
def test_cube_flush_with_the_edge_seen_from_the_front(y):
    cube = ((1.0, y - .02, .75), (1.04, y + .02, .79))
    table = solve([FLOOR, TABLE, BACK_WALL, cube], search_camera())
    pose = choose_dock_pose(table, FOOTPRINT, free_map(), **LIMITS)
    assert pose.yaw == pytest.approx(0, abs=0.02) and not pose.docked
    assert pose.y == pytest.approx(y, abs=0.01)
    assert pose.x + .094 == pytest.approx(1.02 - .12, abs=0.015)


def test_far_objects_are_out_of_reach():
    with pytest.raises(TableError) as error:
        choose((1.3, 0.1))
    text = str(error.value)
    assert '0.300 m from the object: the arm reaches only 0.20 m' in text and '0.500 m' in text
    with pytest.raises(TableError, match='no free edge'):
        choose((1.1, 0), kinds=(BLOCKED, UNKNOWN, BLOCKED, BLOCKED))
    # behind the line of an edge that ends far away
    edge = Edge(FREE, np.array([1, .6, .75]), np.array([1, .3, .75]), np.array([-1, 0]))
    table = Table(Plane(0, 0, .75), .75, None, [edge], np.array([1.1, 0, .77]))
    with pytest.raises(TableError, match='beside the object'):
        choose_dock_pose(table, FOOTPRINT, free_map(), **LIMITS)
    # too short to dock, but not to stop before it
    edge = Edge(FREE, np.array([1, .1, .75]), np.array([1, -.1, .75]), np.array([-1, 0]))
    table = Table(Plane(0, 0, .75), .75, None, [edge], np.array([1.1, 0, .77]))
    with pytest.raises(TableError, match='only 0.20 m long'):
        choose_dock_pose(table, FOOTPRINT, free_map(), **LIMITS)
    table.object_position = np.array([1.03, 0, .77])
    assert not choose_dock_pose(table, FOOTPRINT, free_map(), **LIMITS).docked


@pytest.mark.parametrize('cell, value, distance, error', [
    ((0.80, 0.0), LETHAL, 0.12, 'obstacle'),
    ((0.35, 0.0), LETHAL, 0.12, 'obstacle'),  # the rear at the start of the straight drive
    ((0.25, 0.0), LETHAL, 0.12, None),
    ((0.80, 0.0), NO_INFORMATION, 0.12, 'unknown area'),
    ((0.80, 0.0), 253, 0.12, None),  # inflated
    ((0.65, 0.28), LETHAL, 0.12, None),  # beside the robot
    ((0.98, 0.0), LETHAL, 0.12, None),  # cell of the table itself, when docking
    ((0.98, 0.0), LETHAL, 0.02, None),  # stays before it
    ((0.88, 0.0), LETHAL, 0.02, 'obstacle'),  # below the front of the final pose
    ((0.92, 0.0), LETHAL, 0.02, None),  # between that and the edge
])
def test_the_straight_drive_must_be_free(cell, value, distance, error):
    costmap = free_map()
    mark(costmap, *cell, value)
    if error:
        with pytest.raises(TableError, match=error):
            choose((1 + distance, 0), costmap)
    else:
        choose((1 + distance, 0), costmap)


def test_a_pose_outside_the_costmap_is_refused():
    costmap = free_map()
    costmap.origin = (0.5, -3.0)
    with pytest.raises(TableError, match='leaves the costmap'):
        choose((1.12, 0), costmap)


def turned(yaw, translation):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), np.array(translation, dtype=float)


def test_table_in_another_frame():
    rotation, translation = turned(2.0, (3, -1, 0.1))
    table = table_with((1.12, 0.1))
    table.plane = Plane(0.02, -0.01, 0.74)
    moved = table.transformed(rotation, translation)
    points = table.plane.lift(np.array([[1, 0], [1.3, .5]])) @ rotation.T + translation
    np.testing.assert_allclose(moved.plane.heights(points), 0, atol=1e-12)
    old = dock_pose(table.edges[0], table.object_position, FOOTPRINT, .06, .12)
    new = dock_pose(moved.edges[0], moved.object_position, FOOTPRINT, .06, .12)
    np.testing.assert_allclose((new.x, new.y), (rotation @ (old.x, old.y, 0) + translation)[:2])
    assert new.yaw == pytest.approx(2.0)


class MapNode(FakeNode):
    def __init__(self):
        super().__init__()
        params = {'dock_min_edge_distance': .08, 'standoff_object_distance': .12,
                  'max_edge_distance': .2, 'object_lateral_offset': 0.0, 'max_moved_distance': .02,
                  'max_moved_angle': math.radians(2)}
        old = self.p
        self.p = lambda name: params[name] if name in params else old(name)
        self.pose, self.costmap = turned(0.5, (-1, 0.5, 0)), free_map()
        self.asked = []

    def base_in_map(self, stamp=None):
        self.asked.append(stamp)
        if self.pose is None:
            raise RosError('No transform map -> base_link')
        return self.pose

    def grab_costmap(self):
        if self.costmap is None:
            raise RosError('No costmap')
        return self.costmap

    def footprint(self):
        return FOOTPRINT

    def publish_table(self, table, dock=None):
        self.tables.append((table, dock))


def test_pose_is_in_the_map_of_the_table_image():
    node = MapNode()
    pipeline = GraspPipeline(node)
    detect(pipeline)
    pipeline.find_table()
    dock = pipeline.find_dock_pose()
    assert node.asked == ['t2', None]  # the stamp of the depth image, then now
    rotation, translation = node.pose
    expected = rotation @ (1 - .094, 0, 0) + translation
    assert (dock.x, dock.y) == pytest.approx(expected[:2], abs=0.01)
    assert dock.yaw == pytest.approx(0.5, abs=0.02) and dock.docked
    assert node.tables[-1] == (pipeline.map_table, dock)
    pipeline.clear_table()
    assert pipeline.dock is pipeline.map_table is None and node.tables[-1] == (None, None)


def test_refusals_of_the_pipeline():
    node = MapNode()
    pipeline = GraspPipeline(node)
    with pytest.raises(RosError, match='Find the table first'):
        pipeline.find_dock_pose()
    detect(pipeline)
    pose, node.pose = node.pose, None
    pipeline.find_table()  # works without a map
    with pytest.raises(RosError, match='was not known at "Find table"'):
        pipeline.find_dock_pose()
    node.pose = pose
    pipeline.find_table()
    pipeline.find_dock_pose()
    node.pose = turned(0.5, (-1, 0.55, 0))
    with pytest.raises(RosError, match='moved by 0.05 m and 0 deg'):
        pipeline.find_dock_pose()
    assert pipeline.dock is None and node.tables[-1] == (pipeline.table, None)
    node.pose = turned(0.6, (-1, 0.5, 0))
    with pytest.raises(RosError, match='6 deg in the map'):
        pipeline.find_dock_pose()
    node.pose, node.costmap = pose, None
    with pytest.raises(RosError, match='No costmap'):
        pipeline.find_dock_pose()


@pytest.mark.parametrize('distance, color, count', [
    (0.12, (0, .6, 1), 11), (0.02, (1, .5, 0), 12)])
def test_markers_and_pose_are_in_the_map(distance, color, count):
    from geometry_msgs.msg import PoseStamped
    from rclpy.time import Time
    markers, poses = [], []
    names = {'base_frame': 'base_link', 'map_frame': 'map'}
    ros = SimpleNamespace(
        p=names.__getitem__, table_pub=SimpleNamespace(publish=markers.append),
        dock_pub=SimpleNamespace(publish=poses.append), footprint=lambda: FOOTPRINT,
        get_clock=lambda: SimpleNamespace(now=Time), _pose=lambda xyz, q: PoseStamped())
    GraspNode.publish_table(ros, table_with((1 + distance, 0)), choose((1 + distance, 0)))
    dock = [m for m in markers[0].markers if m.ns == 'dock_pose']
    assert len(dock) == count and {m.header.frame_id for m in dock} == {'map'}
    assert (dock[0].color.r, dock[0].color.g, dock[0].color.b) == pytest.approx(color)
    edges = [m for m in markers[0].markers if m.ns == 'table_edges']
    assert {m.header.frame_id for m in edges} == {'map'}
    assert poses[0].header.frame_id == 'map'


def test_dock_button_needs_the_table(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    node = MapNode()
    window = MainWindow(node, GraspPipeline(node))

    def wait():
        for _ in range(500):
            if not window.worker.busy:
                break
            QTest.qWait(10)
        assert not window.worker.busy

    def click(button):
        assert button.isEnabled()
        button.click()
        wait()

    try:
        wait()
        window.prompt.setText('cube')
        click(window.detect_button)
        assert not window.dock_button.isEnabled()
        click(window.table_button)
        click(window.dock_button)
        assert window.status.text().startswith('Dock, front at the edge | x ')
        node.costmap = None
        click(window.dock_button)
        assert window.status.text() == 'dock pose failed: No costmap'
        assert window.dock_button.isEnabled() and window.table_button.isEnabled()
        click(window.live_button)
        assert not window.dock_button.isEnabled() and node.tables[-1] == (None, None)
        click(window.detect_button)
        click(window.table_button)
        click(window.detect_button)
        assert not window.dock_button.isEnabled()
    finally:
        wait()
        window.close()
        app.processEvents()
