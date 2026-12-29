"""Choose a robot pose from which the Kinect sees an object position on a piece of furniture.

No ROS here. Everything is in the map frame. Proposing poses is separate from checking and rating
them, so that another source of proposals only has to replace propose_around.
"""

import math
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from object_grasping.table import LETHAL, NO_INFORMATION

CLEARANCE = 0.03  # [m] around the footprint, Nav2 needs some room to turn into the pose
FURNITURE_MARGIN = 0.10  # [m] around the known area, its costmap cells begin before it
TARGET_MARGIN = 0.35  # [m] before the target that may be occupied if the furniture is unknown
NEW_DISTANCE, NEW_DIRECTION = 0.35, math.radians(30.0)  # one is enough to be a new view
BEST_DISTANCE = 0.9  # [m] to the target


class ViewpointError(ValueError):
    pass


@dataclass
class Viewpoint:
    x: float
    y: float
    yaw: float
    distance: float  # [m] to the target


def propose_around(target, min_distance, max_distance):
    """Poses on rings around the target, facing it."""
    views = []
    for distance in np.arange(min_distance, max_distance + 0.05, 0.1):
        for direction in np.radians(np.arange(0, 360, 10)):
            views.append(Viewpoint(
                float(target[0] - distance * math.cos(direction)),
                float(target[1] - distance * math.sin(direction)),
                math.remainder(float(direction), 2 * math.pi), float(distance)))
    return views


def check(view, target, footprint, costmap, furniture=None):
    """Why the robot cannot stand there or not see the target, '' if it can."""
    footprint = np.asarray(footprint, dtype=np.float64)
    offset = footprint - footprint.mean(axis=0)
    outline = footprint + CLEARANCE * offset / np.linalg.norm(offset, axis=1, keepdims=True)
    c, s = math.cos(view.yaw), math.sin(view.yaw)
    if costmap.obstacle_in(outline @ np.array([[c, s], [-s, c]]) + (view.x, view.y)):
        return 'blocked by obstacles'
    if not _sees(view, target, costmap, furniture):
        return 'without a free view'
    return ''


def _sees(view, target, costmap, furniture):
    """Whether the straight line to the target is free, up to the furniture below the target."""
    start, end = np.array((view.x, view.y)), np.asarray(target, dtype=np.float64)[:2]
    length = float(np.linalg.norm(end - start))
    area = None
    if furniture is not None and len(furniture) >= 3:
        area = cv2.convexHull(np.array([q[:2] for q in furniture], dtype=np.float32))
    rows, cols = costmap.cost.shape
    for way in np.arange(0.0, length, costmap.resolution / 2):
        point = start + (end - start) * way / length
        if area is None:
            if length - way <= TARGET_MARGIN:
                return True
        elif cv2.pointPolygonTest(area, (float(point[0]), float(point[1])),
                                  True) >= -FURNITURE_MARGIN:
            return True
        col, row = np.floor((point - costmap.origin) / costmap.resolution).astype(int)
        if not (0 <= row < rows and 0 <= col < cols) or \
                costmap.cost[row, col] in (LETHAL, NO_INFORMATION):
            return False
    return True


def is_new(view, target, tried):
    """Whether the view differs clearly from all tried (x, y) positions."""
    direction = math.atan2(view.y - target[1], view.x - target[0])
    return all(
        math.dist((view.x, view.y), position[:2]) >= NEW_DISTANCE
        or abs(math.remainder(direction - math.atan2(
            position[1] - target[1], position[0] - target[0]), 2 * math.pi)) >= NEW_DIRECTION
        for position in tried)


def rate(view, robot):
    """Cost in metres of driving; robot: (x, y, yaw)."""
    return (math.dist((view.x, view.y), robot[:2])
            + 0.1 * abs(math.remainder(view.yaw - robot[2], 2 * math.pi))
            + 0.5 * abs(view.distance - BEST_DISTANCE))


def choose_viewpoint(target, robot, footprint, costmap, furniture=None, tried=(),
                     min_distance=0.7, max_distance=1.2, propose=propose_around):
    """The best Viewpoint that is free, sees the target and is new."""
    usable, reasons = [], Counter()
    for view in propose(target, min_distance, max_distance):
        reason = '' if is_new(view, target, tried) else 'too similar to already tried ones'
        reason = reason or check(view, target, footprint, costmap, furniture)
        if reason:
            reasons[reason] += 1
        else:
            usable.append(view)
    if not usable:
        raise ViewpointError(
            f'No {"further " if len(tried) else ""}viewpoint {min_distance:.1f} to '
            f'{max_distance:.1f} m from the object. Of {sum(reasons.values())} poses '
            + ', '.join(f'{count} are {reason}' for reason, count in reasons.most_common()))
    return min(usable, key=lambda view: rate(view, robot))
