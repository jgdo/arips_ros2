"""Table detection in ray-traced depth images; all scenes are boxes in a frame with z up."""

import math

import numpy as np
import pytest
from sensor_msgs.msg import PointCloud2, PointField

from object_grasping.msg_utils import cloud_msg_to_point_image
from object_grasping.table import (
    BLOCKED, FREE, UNKNOWN, TableError, depth_to_point_image, find_table, project_line)

FLOOR = ((-5, -5, -0.1), (5, 5, 0))
# Front edge at x = 1, 1.4 m wide and 0.7 m deep, 0.75 m high
TABLE = ((1.0, -0.8, 0), (1.7, 0.6, 0.75))
BACK_WALL = ((1.7, -3, 0), (1.8, 3, 2))
SIDE_WALL = ((-1, -0.9, 0), (3, -0.8, 2))  # at the right side, also in front of the table
CUBE = ((1.1, -0.02, 0.75), (1.14, 0.02, 0.79))


class Camera:
    """Pinhole camera looking along +x, pitched down; circle: no depth in the image corners."""

    def __init__(self, size, fov_deg, position, pitch_deg, yaw_deg=0.0, circle=False):
        self.width, self.height = size
        f = self.width / 2 / math.tan(math.radians(fov_deg) / 2)
        self.K = np.array([[f, 0, (self.width - 1) / 2], [0, f, (self.height - 1) / 2], [0, 0, 1]])
        p, y = math.radians(pitch_deg), math.radians(yaw_deg)
        forward = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])
        right = np.array([math.sin(y), -math.cos(y), 0])
        self.R = np.column_stack((right, np.cross(forward, right), forward))
        self.t = np.array(position, dtype=float)
        self.circle = circle

    def render(self, boxes):
        """Depth image and the index of the box seen by each pixel."""
        u, v = np.meshgrid(np.arange(self.width), np.arange(self.height))
        rays = np.dstack(((u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1],
                          np.ones(u.shape))) @ self.R.T
        depth, index = np.full(u.shape, np.inf), np.full(u.shape, -1)
        with np.errstate(divide='ignore', invalid='ignore'):
            for i, (low, high) in enumerate(boxes):
                a, b = (np.array(low) - self.t) / rays, (np.array(high) - self.t) / rays
                near, far = np.fmin(a, b).max(axis=-1), np.fmax(a, b).min(axis=-1)
                hit = (near < far) & (near > 0.05) & (near < depth)
                depth[hit], index[hit] = near[hit], i
        if self.circle:
            depth[np.hypot(u - self.K[0, 2], v - self.K[1, 2]) > self.width / 2] = np.nan
        depth[~np.isfinite(depth)] = np.nan
        return depth, index

    def points(self, depth):
        return depth_to_point_image(depth, self.K) @ self.R.T + self.t


def search_camera(**kwargs):
    return Camera(**{'size': (640, 480), 'fov_deg': 90, 'position': (0, 0, 1.4),
                     'pitch_deg': 45, **kwargs})


def solve(boxes, camera, color=None, noise=0.0, dropout=0.0):
    """Table below the last box, which is seen by the color camera (default: the same)."""
    depth, index = camera.render(boxes)
    random = np.random.default_rng(1)
    depth = depth + random.normal(0, noise, depth.shape) if noise else depth
    depth[random.random(depth.shape) < dropout] = np.nan
    if color is None:
        seen = camera.points(depth)[index == len(boxes) - 1]
    else:
        color_depth, index = color.render(boxes)
        seen = color.points(color_depth)[index == len(boxes) - 1]
    return find_table(camera.points(depth), seen[np.isfinite(seen).all(axis=1)], camera.t)


def side(table, normal, kind=None):
    """The edges facing in a direction."""
    return [e for e in table.edges if e.normal @ normal > 0.99 and kind in (None, e.kind)]


def assert_front(table, x=1.0, tolerance=0.01):
    edge = table.nearest_edge
    assert edge.normal @ (-1, 0) > math.cos(math.radians(1.5))
    np.testing.assert_allclose([edge.start[0], edge.end[0]], x, atol=tolerance)


@pytest.mark.parametrize('position, yaw', [((0, 0, 1.4), 0), ((-0.4, 0.7, 1.4), -25),
                                           ((0.5, -0.3, 1.4), 10)])
def test_walls_are_not_free_edges(position, yaw):
    table = solve([FLOOR, TABLE, BACK_WALL, SIDE_WALL, CUBE],
                  search_camera(position=position, yaw_deg=yaw))
    assert table.height == pytest.approx(0.75, abs=0.002)
    assert_front(table)
    assert table.nearest_edge.length == pytest.approx(1.4, abs=0.03)
    assert table.nearest_edge.distance((1.12, 0, 0.77)) == pytest.approx(0.12, abs=0.01)
    [left] = side(table, (0, 1))
    assert left.kind == FREE and left.start[1] == pytest.approx(0.6, abs=0.01)
    assert {e.kind for e in side(table, (1, 0))} == {BLOCKED}
    assert {e.kind for e in side(table, (0, -1))} == {BLOCKED}
    assert len(table.edges) == 4
    np.testing.assert_allclose(table.extent, (1.4, 0.7), atol=0.03)


def test_thin_table_top_without_a_front():
    top = ((1.0, -0.8, 0.73), (1.7, 0.6, 0.75))
    table = solve([FLOOR, top, CUBE], search_camera())
    assert_front(table)
    assert [e.kind for e in table.edges] == [FREE] * 4  # also the far edge, with floor behind


def test_image_border_is_unknown():
    # The narrow camera sees neither end of the table
    table = solve([FLOOR, TABLE, CUBE], search_camera(fov_deg=40, size=(640, 640)))
    assert_front(table)
    assert table.nearest_edge.length < 1.3
    others = [e for e in table.edges if e is not table.nearest_edge]
    assert {e.kind for e in others if abs(e.normal[1]) > 0.5} == {UNKNOWN}


def test_front_edge_outside_the_image_is_not_invented():
    cube = ((1.4, -0.02, 0.75), (1.44, 0.02, 0.79))
    table = solve([FLOOR, TABLE, cube], search_camera(position=(0.95, 0, 1.4)))
    assert not side(table, (-1, 0), FREE)
    assert side(table, (-1, 0), UNKNOWN)


def test_missing_depth_next_to_the_table_is_unknown():
    camera = search_camera()
    depth, index = camera.render([TABLE, CUBE])  # nothing but the table gives any depth
    depth[camera.points(depth)[..., 2] < 0.745] = np.nan
    points = camera.points(depth)
    table = find_table(points, points[index == 1], camera.t)
    assert {e.kind for e in table.edges} == {UNKNOWN}
    assert table.nearest_edge is None


def test_noise_and_missing_pixels():
    table = solve([FLOOR, TABLE, BACK_WALL, SIDE_WALL, CUBE], search_camera(),
                  noise=0.003, dropout=0.05)
    assert table.height == pytest.approx(0.75, abs=0.005)
    assert_front(table, tolerance=0.015)
    assert not side(table, (1, 0), FREE) and not side(table, (0, -1), FREE)
    assert sum(e.length for e in side(table, (-1, 0), FREE)) > 1.2


def test_depth_and_color_cameras_differ():
    # Like the real Kinect: 90 x 59 deg color image, wide depth image without its corners
    color = Camera((1280, 720), 90, (0.0, 0.032, 1.4), 45)
    depth = Camera((512, 512), 120, (0.0, 0.0, 1.402), 51, circle=True)
    boxes = [FLOOR, TABLE, BACK_WALL, CUBE]
    table = solve(boxes, depth, color)
    assert table.height == pytest.approx(0.75, abs=0.003)
    assert_front(table)
    assert table.nearest_edge.length == pytest.approx(1.4, abs=0.04)
    # Close to the table, the color image does not contain the whole front edge
    color.t, depth.t = color.t + (0.75, 0, 0), depth.t + (0.75, 0, 0)
    table = solve(boxes, depth, color)
    assert_front(table)
    ends = (np.array([table.nearest_edge.start, table.nearest_edge.end]) - color.t) @ color.R
    pixels = ends @ color.K.T
    assert (pixels[:, 0] > 1279 * pixels[:, 2]).any()


def test_tilted_table_view_and_sloped_floor():
    # 4 deg error of the camera tilt in the TF: the table seems to be tilted
    camera = search_camera()
    depth, index = camera.render([FLOOR, TABLE, CUBE])
    tilted = search_camera(pitch_deg=41)
    points = tilted.points(depth)
    table = find_table(points, points[index == 2], tilted.t)
    slope = math.degrees(math.atan(math.hypot(table.plane.a, table.plane.b)))
    assert slope == pytest.approx(4, abs=0.2)
    assert table.nearest_edge.normal @ (-1, 0) > 0.99


@pytest.mark.parametrize('y', [0.58, -0.78])
def test_object_at_a_corner(y):
    cube = ((1.0, y - 0.02, 0.75), (1.04, y + 0.02, 0.79))
    table = solve([FLOOR, TABLE, BACK_WALL, SIDE_WALL, cube], search_camera())
    assert table.height == pytest.approx(0.75, abs=0.002)
    fronts = side(table, (-1, 0), FREE)
    assert fronts and all(abs(e.start[0] - 1.0) < 0.01 for e in fronts)
    assert table.nearest_edge.distance((1.02, y, 0)) < 0.03
    assert not side(table, (0, -1), FREE)


def test_arm_in_front_of_the_edge_is_not_a_free_edge():
    arm = ((0.85, 0.2, 0.78), (0.95, 0.35, 0.9))
    table = solve([FLOOR, TABLE, arm, CUBE], search_camera())
    fronts = side(table, (-1, 0), FREE)
    assert len(fronts) == 2 and all(abs(e.start[0] - 1.0) < 0.01 for e in fronts)
    assert any(e.kind == BLOCKED for e in table.edges)


def test_moved_object_is_refused():
    camera = search_camera()
    depth, index = camera.render([FLOOR, TABLE, CUBE])
    points = camera.points(depth)
    moved = points[index == 2] + (0.0, 0.1, 0.0)
    with pytest.raises(TableError, match='no longer where it was detected'):
        find_table(points, moved, camera.t)


@pytest.mark.parametrize('boxes', [
    [CUBE],  # nothing below the object
    [((-5, -5, -0.1), (5, 5, 0)), CUBE],  # only the floor, far below
])
def test_no_table(boxes):
    with pytest.raises(TableError):
        solve(boxes, search_camera())


def test_steep_surface_is_not_a_table():
    camera = search_camera()
    depth, index = camera.render([FLOOR, TABLE, CUBE])
    points = camera.points(depth)
    points[..., 2] += 0.4 * (points[..., 0] - 1.12)  # 22 deg
    with pytest.raises(TableError, match='No horizontal surface'):
        find_table(points, points[index == 2], camera.t)


def test_project_line_cuts_off_points_behind_the_camera():
    K = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1.0]])
    line = np.array([[0, 0, 1], [0, 0, -1], [1, 0, -1], [1, 0, 1.0]])
    first, second = project_line(line, np.eye(3), np.zeros(3), K)
    np.testing.assert_allclose(first, [[50, 50], [50, 50]])
    np.testing.assert_allclose(second[-1], [150, 50])
    assert len(project_line(line, np.eye(3), np.zeros(3), K, closed=True)) == 1
    assert project_line(line[1:3], np.eye(3), np.zeros(3), K) == []


def test_point_cloud_with_padding_keeps_its_image_layout():
    height, width, point_step = 3, 4, 20
    row_step = width * point_step + 8
    data = np.zeros((height, row_step), np.uint8)
    expected = np.arange(36, dtype=np.float32).reshape(3, 4, 3) + 1
    for v in range(height):
        for u in range(width):
            data[v, u * point_step + 4:u * point_step + 16] = expected[v, u].view(np.uint8)
    data[1, 2 * point_step + 4:2 * point_step + 16] = 0  # no depth
    cloud = PointCloud2(
        height=height, width=width, point_step=point_step, row_step=row_step,
        data=data.tobytes(), fields=[
            PointField(name=n, offset=4 + 4 * i, datatype=PointField.FLOAT32, count=1)
            for i, n in enumerate('xyz')])
    points = cloud_msg_to_point_image(cloud)
    assert np.isnan(points[1, 2]).all()
    points[1, 2] = expected[1, 2]
    np.testing.assert_array_equal(points, expected)
    cloud.height, cloud.width = 1, 12
    with pytest.raises(ValueError, match='not organized'):
        cloud_msg_to_point_image(cloud)
