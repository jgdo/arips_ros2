import importlib.util
from math import atan2, cos, hypot, radians, sin
from pathlib import Path

import cv2
import numpy as np
import pytest

SCRIPT = Path(__file__).parents[1] / 'scripts' / 'sample_grasp_poses.py'
spec = importlib.util.spec_from_file_location('sample_grasp_poses', SCRIPT)
poses = importlib.util.module_from_spec(spec)
spec.loader.exec_module(poses)


def make_space(tmp_path, blocked=()):
    """10 cm map from (-3, -3) to (1, 2): free up to the table front, minus blocked boxes."""
    free = np.full((50, 40), 255, np.uint8)  # row 0 at the lowest y

    def block(x0, y0, x1, y1):
        free[round((y0 + 3) * 10):round((y1 + 3) * 10), round((x0 + 3) * 10):round((x1 + 3) * 10)] = 0

    block(-.4, -3, 1, 2)
    for box in blocked:
        block(*box)
    cv2.imwrite(str(tmp_path / 'map.pgm'), free[::-1])
    (tmp_path / 'map.yaml').write_text(
        'image: map.pgm\nresolution: 0.1\norigin: [-3, -3, 0]\nfree_thresh: 0.196\n')
    return poses.FreeSpace(str(tmp_path / 'map.yaml'))


def test_poses_are_repeatable_and_cover_near_middle_and_far(tmp_path):
    space = make_space(tmp_path)
    samples = poses.sample_poses(space, 3, 9)
    assert samples == poses.sample_poses(space, 3, 9)
    assert samples[:4] == poses.sample_poses(space, 3, 4)  # --go I picks the listed pose
    assert samples != poses.sample_poses(space, 4, 9)
    for i, (x, y, yaw) in enumerate(samples):
        dx, dy = poses.CUBE[0] - x, poses.CUBE[1] - y
        assert poses.DISTANCES[i % 3] <= hypot(dx, dy) <= poses.DISTANCES[i % 3 + 1]
        error = yaw - atan2(dy, dx)
        assert abs(atan2(sin(error), cos(error))) <= radians(15) + 1e-9
        assert space.robot_fits(x, y, yaw) and space.sees_cube(x, y)


def test_robot_outline_must_be_free(tmp_path):
    # Heading 0: the front is 9.4 cm before the wheel center, the back 32.6 cm behind it.
    space = make_space(tmp_path, blocked=[(-2, -1, -1.5, 0)])
    assert space.robot_fits(-1.1, -.5, 0.)
    assert not space.robot_fits(-1.2, -.5, 0.)
    assert not space.robot_fits(-.45, -.5, 0.)
    assert not space.robot_fits(-2.95, -2., 0.)  # partly outside the map


@pytest.mark.parametrize('blocked, x, y, visible', [
    ((), -1.3, -.62, True),
    ([(-1., -.8, -.9, -.4)], -1.3, -.62, False),
    ((), -.7, .5, False),  # would look over the side of the table
    ((), 0., .5, False),
])
def test_line_of_sight_goes_over_the_front_edge(tmp_path, blocked, x, y, visible):
    assert make_space(tmp_path, blocked).sees_cube(x, y) is visible
