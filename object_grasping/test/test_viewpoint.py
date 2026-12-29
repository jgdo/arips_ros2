"""Choice of a viewpoint on synthetic costmaps. The target lies on a table x 1..1.7, y -0.8..0.6."""

import math

import numpy as np
import pytest

from object_grasping.table import LETHAL, NO_INFORMATION, Costmap
from object_grasping.viewpoint import (
    Viewpoint, ViewpointError, check, choose_viewpoint, is_new, propose_around)

FOOTPRINT = np.array([[.094, -.087], [.094, .087], [-.029, .210], [-.203, .210],
                      [-.326, .087], [-.326, -.087], [-.203, -.210], [-.029, -.210]])
TABLE = [(1.0, -0.8), (1.7, -0.8), (1.7, 0.6), (1.0, 0.6)]
TARGET = (1.12, 0.0, 0.77)


def fill(costmap, x, y, value=LETHAL):
    (left, low), (right, high) = (
        np.floor((np.array((a, b)) - costmap.origin) / costmap.resolution).astype(int)
        for a, b in zip(x, y))
    costmap.cost[low:high + 1, left:right + 1] = value


@pytest.fixture
def room():
    costmap = Costmap(np.full((120, 120), 100, np.uint8), 0.05, (-3.0, -3.0))  # inflated only
    fill(costmap, (0.96, 1.7), (-0.8, 0.6))
    return costmap


def choose(costmap, robot=(-0.5, 0.0, 0.0), **kwargs):
    return choose_viewpoint(TARGET, robot, FOOTPRINT, costmap, TABLE, **kwargs)


def test_near_pose_facing_the_target(room):
    view = choose(room)
    assert view.yaw == pytest.approx(math.atan2(-view.y, 1.12 - view.x))
    assert 0.7 <= view.distance <= 1.2 and view.x < 0.5
    assert math.dist((view.x, view.y), TARGET[:2]) == pytest.approx(view.distance)
    assert check(view, TARGET, FOOTPRINT, room, TABLE) == ''


def test_furniture_does_not_block_the_view_but_the_robot(room):
    front = Viewpoint(0.2, 0.0, 0.0, 0.92)
    assert check(front, TARGET, FOOTPRINT, room, TABLE) == ''
    # The target is 0.12 m behind the edge, less than what may be occupied without furniture
    assert check(front, TARGET, FOOTPRINT, room) == ''
    assert check(Viewpoint(0.9, 0.0, 0.0, 0.22), TARGET, FOOTPRINT, room, TABLE) == \
        'blocked by obstacles'
    # From behind over the whole table: only known furniture is ignored
    behind = Viewpoint(2.2, 0.0, math.pi, 1.08)
    assert check(behind, TARGET, FOOTPRINT, room, TABLE) == ''
    assert check(behind, TARGET, FOOTPRINT, room) == 'without a free view'


@pytest.mark.parametrize('value', [LETHAL, NO_INFORMATION])
def test_wall_in_between(room, value):
    fill(room, (0.7, 0.7), (-0.3, 0.3), value)
    assert check(Viewpoint(0.2, 0.0, 0.0, 0.92), TARGET, FOOTPRINT, room, TABLE) == \
        'without a free view'
    view = choose(room)
    assert abs(view.y) > 0.3


def test_unknown_floor_and_the_edge_of_the_map_are_refused(room):
    fill(room, (-0.1, 0.1), (-0.1, 0.1), NO_INFORMATION)
    assert check(Viewpoint(0.2, 0.0, 0.0, 0.92), TARGET, FOOTPRINT, room, TABLE) == \
        'blocked by obstacles'
    assert check(Viewpoint(-2.9, 0.0, 0.0, 4.0), TARGET, FOOTPRINT, room, TABLE) == \
        'blocked by obstacles'


def test_tried_views_lead_to_others_until_none_is_left(room):
    tried = []
    for _ in range(30):
        try:
            view = choose(room, tried=tried)
        except ViewpointError as error:
            assert 'No further viewpoint' in str(error) and 'already tried' in str(error)
            break
        assert is_new(view, TARGET, tried)
        tried.append((view.x, view.y))
    assert 3 <= len(tried) < 30


def test_new_by_distance_or_by_direction():
    view = Viewpoint(0.2, 0.0, 0.0, 0.92)
    assert is_new(view, TARGET, [])
    assert not is_new(view, TARGET, [(0.1, 0.1)])
    assert is_new(view, TARGET, [(-0.2, 0.0)])
    close = (1.12 - 0.4 * math.cos(0.7), 0.4 * math.sin(0.7))
    assert is_new(Viewpoint(0.72, 0.0, 0.0, 0.4), TARGET, [close])


def test_nothing_usable_names_the_reasons(room):
    room.cost[:] = LETHAL
    with pytest.raises(ViewpointError, match='^No viewpoint 0.7 to 1.2 m .* are blocked by'):
        choose(room)


def test_the_proposals_can_be_replaced(room):
    wanted = Viewpoint(0.0, 0.3, -0.26, 1.16)
    assert choose(room, propose=lambda *_: [wanted]) is wanted
    assert len(propose_around(TARGET, 0.7, 1.2)) == 6 * 36
