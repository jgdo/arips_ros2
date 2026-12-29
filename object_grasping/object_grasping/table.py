"""Find the table below a detected object, and the robot pose at its edge to reach the object.

The table is found in the organized point image of a depth camera.

No ROS here. All points, positions and edges are in one frame whose z axis points up
(base_link; the map for the robot pose). The depth image is only used through its own pixels:
it may have any field of view, resolution and pose relative to the color camera in which the
object was detected.
"""

import math
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

# What lies next to a part of the table boundary
FREE = 'free'  # the surroundings are lower: the table really ends here
BLOCKED = 'blocked'  # something rises above the table: a wall, an object or the robot arm
UNKNOWN = 'unknown'  # end of the image or no depth: the table may continue

MAX_TILT = math.radians(10.0)  # of the table normal
RING_GAP = 0.02  # [m] around the object left out of the plane fit, its edges have noisy depth
RING_WIDTH = 0.25
SEARCH_BELOW, SEARCH_ABOVE = 0.15, 0.02  # [m] table height relative to the object's low points
FIT_TOLERANCE = 0.01  # [m] from the plane
PLANE_TOLERANCE = 0.015
MAX_SLOPE = 0.5  # steeper pixels belong to walls and table fronts that cross the plane height
MIN_POINTS = 50
MIN_SHARE = 0.4  # of the points around the object at table height that lie on one plane
SIMPLIFY = 0.02  # [m] deviation of the boundary polygon
MIN_EDGE_LENGTH = 0.10  # [m] shorter parts are only in the polygon
# A free edge lies between the last table pixel and the first lower one. With pixels without
# depth between them, this is the largest distance of the two on the table plane.
MAX_EDGE_GAP = 0.04
MATCH_DISTANCE = 0.025  # [m] of an object point to the newer depth image

# Robot pose at the edge
START_GAP = 0.30  # [m] robot front to edge where the straight drive starts, as in DockAtEdge
# When docking, the last centimetres are not checked for obstacles: the costmap cells of the
# table itself may begin there.
CHECK_GAP = 0.05
END_MARGIN = 0.03  # [m] of edge on both sides of the flat robot front
MAX_BESIDE = 0.12  # [m] of the object from the middle of the robot, still in reach of the arm
MAX_OBJECT_GAP = 0.25  # [m] interruption of an edge by the object standing at it
# Arrival, measured with the localization
MAX_DOCK_GAP, MAX_DOCK_TURN = 0.03, math.radians(3.0)
OBJECT_AHEAD, OBJECT_BESIDE = (0.05, 0.20), 0.13  # [m] from the middle of the robot front
LETHAL, NO_INFORMATION = 254, 255  # costs of nav2_costmap_2d


class TableError(ValueError):
    pass


@dataclass
class Plane:
    """z = a x + b y + c"""

    a: float
    b: float
    c: float

    def z(self, xy):
        xy = np.asarray(xy)
        return self.a * xy[..., 0] + self.b * xy[..., 1] + self.c

    def heights(self, points):
        """Signed distance of points from the plane, positive above."""
        return (points[..., 2] - self.z(points)) / math.sqrt(1 + self.a ** 2 + self.b ** 2)

    def lift(self, xy):
        return np.column_stack((xy, self.z(xy)))

    def transformed(self, rotation, translation):
        normal = rotation @ (-self.a, -self.b, 1.0)
        a, b = -normal[:2] / normal[2]
        x, y, z = rotation @ (0.0, 0.0, self.c) + translation
        return Plane(a, b, z - a * x - b * y)


@dataclass
class Edge:
    kind: str  # FREE, BLOCKED or UNKNOWN
    start: np.ndarray  # xyz on the table plane
    end: np.ndarray
    normal: np.ndarray  # horizontal unit vector (xy) pointing away from the table

    @property
    def length(self):
        return float(np.linalg.norm(self.end[:2] - self.start[:2]))

    def distance(self, position):
        """Horizontal distance of a position to the edge."""
        line = self.end[:2] - self.start[:2]
        offset = np.asarray(position)[:2] - self.start[:2]
        along = np.clip(offset @ line / (line @ line), 0.0, 1.0)
        return float(np.linalg.norm(offset - along * line))


@dataclass
class Table:
    plane: Plane
    height: float  # z of the plane at the object
    polygon: np.ndarray  # Nx3 visible boundary on the plane, counterclockwise from above
    edges: list = field(default_factory=list)  # all kinds, in the order of the polygon
    object_position: np.ndarray = None

    @property
    def nearest_edge(self):
        """The free edge closest to the object, None if no edge is free."""
        free = [edge for edge in self.edges if edge.kind == FREE]
        return min(free, key=lambda edge: edge.distance(self.object_position), default=None)

    @property
    def extent(self):
        """(longer, shorter) side [m] of the smallest rectangle around the visible part."""
        size = cv2.minAreaRect(self.polygon[:, :2].astype(np.float32))[1]
        return max(size), min(size)

    def transformed(self, rotation, translation):
        """The same table in another frame whose z axis points up."""
        def move(points):
            return np.asarray(points) @ rotation.T + translation

        edges = []
        for edge in self.edges:
            normal = rotation[:2, :2] @ edge.normal
            edges.append(Edge(edge.kind, move(edge.start), move(edge.end),
                              normal / np.linalg.norm(normal)))
        plane, position = self.plane.transformed(rotation, translation), move(self.object_position)
        return Table(plane, float(plane.z(position)), move(self.polygon), edges, position)


@dataclass
class Costmap:
    cost: np.ndarray  # HxW uint8, row 0 at the lowest y
    resolution: float
    origin: tuple  # xy of the outer corner of cell (0, 0)

    def obstacle_in(self, polygon):
        """What keeps the robot out of a convex polygon, '' if nothing.

        Counts cells with their center inside. Inflated costs are fine. Unknown cells are not:
        DockAtEdge refuses them too.
        """
        polygon = np.asarray(polygon, dtype=np.float64)
        low = np.floor((polygon.min(axis=0) - self.origin) / self.resolution).astype(int)
        high = np.floor((polygon.max(axis=0) - self.origin) / self.resolution).astype(int)
        rows, cols = self.cost.shape
        if (low < 0).any() or high[0] >= cols or high[1] >= rows:
            return 'the way to it leaves the costmap'
        col, row = np.meshgrid(np.arange(low[0], high[0] + 1), np.arange(low[1], high[1] + 1))
        centers = (np.dstack((col, row)) + 0.5) * self.resolution + self.origin
        sides = np.roll(polygon, -1, axis=0) - polygon
        offset = centers[..., None, :] - polygon
        cross = sides[:, 0] * offset[..., 1] - sides[:, 1] * offset[..., 0]
        inside = (cross >= 0).all(axis=-1) | (cross <= 0).all(axis=-1)
        cost = self.cost[row, col]
        for value, text in ((LETHAL, 'obstacle'), (NO_INFORMATION, 'unknown area')):
            hits = centers[inside & (cost == value)]
            if len(hits):
                x, y = hits.mean(axis=0)
                return f'{text} before it around ({x:.2f}, {y:.2f}) m, {len(hits)} costmap cell(s)'
        return ''


@dataclass
class Arrival:
    """Where the robot really stands at the table."""

    gap: float  # [m] from the closest point of the robot front to the edge
    turn: float  # [rad] from the wanted heading
    ahead: float  # [m] of the object from the middle of the robot front
    left: float


@dataclass
class DockPose:
    """Robot pose facing a table edge, in the frame of the footprint.

    Docked, the front is at the edge. Otherwise (stand-off) the object is so close to the edge
    that the arm needs a gap.
    """

    x: float
    y: float
    yaw: float
    docked: bool
    gap: float  # robot front to edge, 0 when docked
    distance: float  # of the object behind the edge, negative beyond it
    left: float  # of the object from the middle of the robot, negative = right
    rejected: list = field(default_factory=list)  # reasons against edges closer to the object

    def place(self, points, back=0.0):
        """Points in the robot frame -> xy, with the robot this far before the pose."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        points = np.asarray(points, dtype=np.float64) - (back, 0.0)
        return points @ np.array([[c, s], [-s, c]]) + (self.x, self.y)

    def drive_area(self, footprint):
        """Convex polygon covered on the straight drive to the edge, as far as it must be free."""
        last = CHECK_GAP if self.docked else self.gap
        area = np.vstack([self.place(footprint, gap - self.gap)
                          for gap in (max(START_GAP, last), last)])
        return cv2.convexHull(area.astype(np.float32))[:, 0]

    def arrival(self, x, y, yaw, footprint, position):
        """Compare the robot pose with this one; position: of the object."""
        footprint = np.asarray(footprint, dtype=np.float64)
        front = footprint[:, 0].max()
        robot = replace(self, x=x, y=y, yaw=yaw)
        toward = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        edge = self.place([(front + self.gap, 0.0)])[0]
        c, s = math.cos(yaw), math.sin(yaw)
        ahead, left = np.array([[c, s], [-s, c]]) @ (np.asarray(position)[:2] - (x, y))
        return Arrival(float(((edge - robot.place(footprint)) @ toward).min()),
                       math.remainder(yaw - self.yaw, 2 * math.pi), float(ahead - front),
                       float(left))

    def arrival_problem(self, arrival):
        """Why the robot is not where the arm needs it, '' if it is."""
        if self.docked and abs(arrival.gap) > MAX_DOCK_GAP:
            return f'it is not docked, its front is {arrival.gap:.3f} m from the edge'
        if self.docked and abs(arrival.turn) > MAX_DOCK_TURN:
            return f'it is turned by {math.degrees(arrival.turn):.1f} deg to the edge'
        low, high = OBJECT_AHEAD
        if not self.docked and not low <= arrival.ahead <= high:
            return (f'the object is {arrival.ahead:.3f} m in front of it instead of '
                    f'{low:.2f}-{high:.2f} m')
        if abs(arrival.left) > OBJECT_BESIDE:
            return f'the object is {abs(arrival.left):.3f} m beside its middle'
        return ''

    def lines(self, footprint):
        """Robot outline, an arrow in driving direction and the gap as a list of (start, end)
        xy."""
        outline = self.place(footprint)
        front = np.max(np.asarray(footprint)[:, 0])
        tail, tip, left, right, edge = self.place(
            [(front - 0.25, 0), (front, 0), (front - 0.07, 0.05), (front - 0.07, -0.05),
             (front + self.gap, 0)])
        lines = [*zip(outline, np.roll(outline, -1, axis=0)), (tail, tip), (left, tip),
                 (right, tip)]
        return lines if self.docked else [*lines, (tip, edge)]


def depth_to_point_image(depth_m, K):
    """Back-project an undistorted depth image [m] to an HxWx3 point image, NaN = no depth."""
    height, width = depth_m.shape
    z = np.where(np.isfinite(depth_m) & (depth_m > 0), depth_m, np.nan).astype(np.float64)
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    return np.dstack(((u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z))


def find_table(points, object_points, camera_position):
    """Find the horizontal surface the object stands on and its boundary.

    points: HxWx3 point image of the depth camera, NaN = no depth.
    object_points: Nx3 points of the object, from any camera.
    camera_position: xyz of the depth camera.
    """
    points = np.asarray(points, dtype=np.float64)
    object_points = np.asarray(object_points, dtype=np.float64)
    camera_position = np.asarray(camera_position, dtype=np.float64)
    if len(object_points) == 0:
        raise TableError('The object has no 3D points')
    ring = _ring_around(points, object_points)
    plane = _fit_ring(points[ring])
    if camera_position[2] <= plane.z(camera_position):
        raise TableError('The camera is not above the table')
    _check_object_in_place(points, object_points, plane)
    for _ in range(2):
        inside, surface = _surface(points, plane, ring)
        plane = _fit_plane(points[surface & (np.abs(plane.heights(points)) < FIT_TOLERANCE)])
    inside, surface = _surface(points, plane, ring)
    boundary, labels = _boundary(points, plane, inside, surface, camera_position)
    corners = _simplify(boundary, SIMPLIFY)
    position = object_points.mean(axis=0)
    return Table(plane, float(plane.z(position)), plane.lift(boundary[corners]),
                 _edges(boundary, labels, corners, plane), position)


def _ring_around(points, object_points):
    center = object_points[:, :2].mean(axis=0)
    radius = np.percentile(np.linalg.norm(object_points[:, :2] - center, axis=1), 95)
    low = np.percentile(object_points[:, 2], 5)
    with np.errstate(invalid='ignore'):
        distance = np.linalg.norm(points[..., :2] - center, axis=-1) - radius
        return ((distance > RING_GAP) & (distance < RING_GAP + RING_WIDTH)
                & (points[..., 2] > low - SEARCH_BELOW) & (points[..., 2] < low + SEARCH_ABOVE))


def _fit_plane(points):
    if len(points) < 3:
        raise TableError('No table surface found around the object')
    A = np.column_stack((points[:, :2], np.ones(len(points))))
    return Plane(*np.linalg.lstsq(A, points[:, 2], rcond=None)[0])


def _fit_ring(points, iterations=300, max_points=3000):
    """RANSAC for a nearly horizontal plane, refined by least squares."""
    if len(points) < MIN_POINTS:
        raise TableError('Too few depth points around the object')
    random = np.random.default_rng(0)
    sample = points if len(points) <= max_points else \
        points[random.choice(len(points), max_points, replace=False)]
    p0, p1, p2 = sample[random.integers(len(sample), size=(iterations, 3))].transpose(1, 0, 2)
    normals = np.cross(p1 - p0, p2 - p0)
    length = np.linalg.norm(normals, axis=1)
    good = np.abs(normals[:, 2]) > math.cos(MAX_TILT) * np.maximum(length, 1e-9)
    if good.any():
        normals = normals[good] / length[good, None]
        offsets = np.einsum('ij,ij->i', normals, p0[good])
        inliers = np.abs(normals @ sample.T - offsets[:, None]) < FIT_TOLERANCE
        best = int(inliers.sum(axis=1).argmax())
        near = np.abs(points @ normals[best] - offsets[best]) < FIT_TOLERANCE
        if near.sum() >= max(MIN_POINTS, MIN_SHARE * len(points)):
            return _fit_plane(points[near])
    raise TableError('No horizontal surface around the object')


def _check_object_in_place(points, object_points, plane):
    """The robot or the object may have moved between the detection and the depth image."""
    raised = object_points[plane.heights(object_points) > 0.01]
    if len(raised) < 10:
        return  # flat object
    raised = raised[::max(1, len(raised) // 200)]
    with np.errstate(invalid='ignore'):
        near = ((points > raised.min(axis=0) - MATCH_DISTANCE)
                & (points < raised.max(axis=0) + MATCH_DISTANCE)).all(axis=-1)
    current = points[near & (plane.heights(points) > 0.005)]
    found = 0.0
    if len(current):
        current = current[::max(1, len(current) // 2000)]
        distance = np.linalg.norm(raised[:, None] - current[None], axis=-1).min(axis=1)
        found = (distance < MATCH_DISTANCE).mean()
    if found < 0.5:
        raise TableError('The object is no longer where it was detected, detect it again')


def _surface(points, plane, ring):
    """Masks of the table seen in the image: with small gaps closed, and its real pixels."""
    heights = plane.heights(points)
    with np.errstate(invalid='ignore'):
        surface = np.abs(heights) < PLANE_TOLERANCE
    # A wall next to the table also has pixels at the height of the plane. They differ in slope:
    # along both image axes, a table pixel is level at least towards one side.
    step = max(2, points.shape[1] // 200)
    for axis in (0, 1):
        level = np.zeros_like(surface)
        for shift in (step, -step):
            other = _shifted(points, shift, axis)
            with np.errstate(invalid='ignore', divide='ignore'):
                slope = (np.abs(plane.heights(other) - heights)
                         / np.linalg.norm(other - points, axis=-1))
                level |= slope < MAX_SLOPE
        surface &= level
    # (the image is extended, so that its border does not count as a gap)
    closed = cv2.morphologyEx(np.pad(surface, 4).astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((5, 5), np.uint8))[4:-4, 4:-4]
    # Remove thin remains of walls next to the table
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, labels = cv2.connectedComponents(closed)
    around_object = np.bincount(labels[ring & surface], minlength=2)
    around_object[0] = 0
    if around_object.max() < MIN_POINTS:
        raise TableError('No table surface found around the object')
    inside = labels == around_object.argmax()
    return inside, surface & inside


def _shifted(points, shift, axis):
    """The points shift pixels further along an axis, NaN outside of the image."""
    result = np.full_like(points, np.nan)
    source, target = [slice(None)] * 2, [slice(None)] * 2
    source[axis] = slice(shift, None) if shift > 0 else slice(None, shift)
    target[axis] = slice(None, -shift) if shift > 0 else slice(-shift, None)
    result[tuple(target)] = points[tuple(source)]
    return result


def _boundary(points, plane, inside, surface, camera_position):
    """Outer boundary on the plane as Nx2 xy, counterclockwise, and what lies next to it."""
    height, width = inside.shape
    reach = max(6, width // 64)  # how many pixels outwards to look for the surroundings
    contours, _ = cv2.findContours(inside.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=len)[:, 0]
    contour = contour[surface[contour[:, 1], contour[:, 0]]]
    if len(contour) < 8:
        raise TableError('The visible table surface is too small')
    # Outward direction from the blurred mask, with nothing but background outside of the image
    pad = reach + 1
    blurred = cv2.GaussianBlur(np.pad(inside, pad).astype(np.float32), (0, 0), 2.0)
    u, v = contour.T
    outward = -np.column_stack((cv2.Sobel(blurred, cv2.CV_32F, 1, 0)[v + pad, u + pad],
                                cv2.Sobel(blurred, cv2.CV_32F, 0, 1)[v + pad, u + pad]))
    outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-9)

    def crossing(seen):
        """xy where the view rays to the points cross the plane."""
        above = plane.heights(camera_position)
        ray = above / (above - plane.heights(seen))
        return (camera_position + ray[:, None] * (seen - camera_position))[:, :2]

    xy = points[v, u, :2].copy()
    last = points[v, u].copy()  # outermost pixel so far that is at the height of the plane
    labels = np.full(len(contour), UNKNOWN, dtype=object)
    open_ = np.ones(len(contour), dtype=bool)
    for step in range(1, reach + 1):
        pixels = np.round(contour + step * outward).astype(int)
        open_ &= ((pixels >= 0) & (pixels < (width, height))).all(axis=1)
        index = np.nonzero(open_)[0]
        pu, pv = pixels[index].T
        outside = ~inside[pv, pu]
        index, seen = index[outside], points[pv[outside], pu[outside]]
        offset = plane.heights(seen)
        with np.errstate(invalid='ignore'):
            higher, lower = offset > PLANE_TOLERANCE, offset < -PLANE_TOLERANCE
        labels[index[higher]] = BLOCKED
        # The table ends between the view rays to the last pixel at its height and to the lower
        # one. If the last pixel is already on the front below the edge, it marks the edge.
        low = index[lower]
        start = crossing(last[low])
        gap = crossing(seen[lower]) - start
        width_on_plane = np.linalg.norm(gap, axis=1)
        overshoot = np.linalg.norm(start - last[low, :2], axis=1)
        sharp = (width_on_plane < MAX_EDGE_GAP) | (step == 1)
        labels[low[sharp]] = FREE
        share = np.maximum(0.5 - overshoot / np.maximum(width_on_plane, 1e-9), 0.0)
        xy[low[sharp]] = (last[low, :2] + share[:, None] * gap)[sharp]
        level = ~higher & ~lower & np.isfinite(offset)
        last[index[level]] = seen[level]
        open_[index[higher | lower]] = False
    labels = _smooth(labels)
    if cv2.contourArea(xy.astype(np.float32), oriented=True) < 0:
        xy, labels = xy[::-1], labels[::-1]
    return xy, labels


def _smooth(labels, half_window=3):
    """Majority of each boundary point and its neighbours."""
    kinds = np.array([FREE, BLOCKED, UNKNOWN], dtype=object)
    votes = [sum(np.roll(labels == kind, shift).astype(int)
                 for shift in range(-half_window, half_window + 1)) for kind in kinds]
    return kinds[np.argmax(votes, axis=0)]


def _simplify(points, tolerance):
    """Douglas-Peucker for a closed line: sorted indices of the points to keep."""
    first = int(np.linalg.norm(points - points.mean(axis=0), axis=1).argmax())
    second = int(np.linalg.norm(points - points[first], axis=1).argmax())
    first, second = sorted((first, second))
    count, closed = len(points), np.vstack((points, points))
    keep, stack = {first, second}, [(first, second), (second, first + count)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        line, offset = closed[b] - closed[a], closed[a + 1:b] - closed[a]
        along = np.clip(offset @ line / max(line @ line, 1e-12), 0.0, 1.0)
        distance = np.linalg.norm(offset - along[:, None] * line, axis=1)
        if distance.max() > tolerance:
            middle = a + 1 + int(distance.argmax())
            keep.add(middle % count)
            stack += [(a, middle), (middle, b)]
    return np.array(sorted(keep))


def _edges(boundary, labels, corners, plane):
    """Split the polygon sides where the kind changes and fit a line to each part."""
    count, parts = len(boundary), []
    for corner, following in zip(corners, np.append(corners[1:], corners[0] + count)):
        side = np.arange(corner, following + 1) % count
        changes = np.nonzero(labels[side[1:]] != labels[side[:-1]])[0] + 1
        parts += [(labels[part[0]], boundary[part]) for part in np.split(side, changes)]
    # Join parts of one straight edge that were separated by noise or a small obstacle
    joined = []
    for kind, part in parts:
        if np.linalg.norm(part[-1] - part[0]) < MIN_EDGE_LENGTH:
            continue
        if joined and joined[-1][0] == kind and _continues(joined[-1][1], part):
            joined[-1] = (kind, np.vstack((joined[-1][1], part)))
        else:
            joined.append((kind, part))
    if len(joined) > 1 and joined[0][0] == joined[-1][0] and \
            _continues(joined[-1][1], joined[0][1]):
        kind, part = joined.pop()
        joined[0] = (kind, np.vstack((part, joined[0][1])))
    edges = []
    for kind, part in joined:
        center, direction = _fit_line(part)
        ends = center + np.outer((part[[0, -1]] - center) @ direction, direction)
        start, end = plane.lift(ends)
        # The table is to the left of a counterclockwise boundary
        edges.append(Edge(kind, start, end, np.array([direction[1], -direction[0]])))
    return edges


def _fit_line(part):
    """Robust line through a part of the boundary: (point, unit direction along the part)."""
    # Boundary points at the corners are rounded off
    ends = np.linalg.norm(part[:, None] - part[[0, -1]], axis=-1).min(axis=1)
    middle = part[ends > 0.02]
    points = middle if len(middle) >= 5 else part
    dx, dy, x, y = cv2.fitLine(points.astype(np.float32), cv2.DIST_HUBER, 0.003, 0.001,
                               0.001).ravel()
    direction = np.array([dx, dy], dtype=np.float64)
    if direction @ (part[-1] - part[0]) < 0:
        direction = -direction
    return np.array([x, y], dtype=np.float64), direction


def _continues(first, second, max_gap=0.10, max_angle=math.radians(6.0)):
    if np.linalg.norm(second[0] - first[-1]) > max_gap:
        return False
    (p, d), (q, e) = _fit_line(first), _fit_line(second)
    if d @ e < math.cos(max_angle):
        return False
    middle = (first[-1] + second[0]) / 2
    apart = [(middle - point) @ (-line[1], line[0]) for point, line in ((p, d), (q, e))]
    return abs(apart[0] - apart[1]) < SIMPLIFY


def _edge_needed(footprint):
    """Length of edge to dock at: the flat robot front and a margin."""
    footprint = np.asarray(footprint)
    flat = footprint[footprint[:, 0] > footprint[:, 0].max() - 0.005, 1]
    return float(np.ptp(flat)) + 2 * END_MARGIN


def dock_pose(edge, position, footprint, dock_min_distance, standoff_distance,
              lateral_offset=0.0):
    """DockPose at an edge for an object at a position.

    footprint: Nx2 robot outline; +x is the driving direction. An object at least
    dock_min_distance behind the edge gets a docked pose, a closer one a pose with the object
    standoff_distance in front of the robot. lateral_offset: wanted DockPose.left; the ends of
    the edge can give another one.
    """
    footprint = np.asarray(footprint, dtype=np.float64)
    position = np.asarray(position)[:2]
    front = footprint[:, 0].max()
    margin = min(_edge_needed(footprint) / 2, edge.length / 2)
    along = (edge.end[:2] - edge.start[:2]) / edge.length
    left = float(along @ (edge.normal[1], -edge.normal[0]))  # +-1, along to the robot's left
    place = float((position - edge.start[:2]) @ along)
    used = float(np.clip(place - lateral_offset * left, margin, edge.length - margin))
    distance = float((edge.start[:2] - position) @ edge.normal)
    docked = distance >= dock_min_distance
    gap = 0.0 if docked else standoff_distance - distance
    x, y = edge.start[:2] + used * along + (front + gap) * edge.normal
    return DockPose(float(x), float(y), math.atan2(-edge.normal[1], -edge.normal[0]),
                    docked, gap, distance, (place - used) * left)


def _join_at_object(edges, position):
    """Join two free edges on one line that are only interrupted by the object."""
    for i, first in enumerate(edges):
        for second in edges[i + 1:]:
            along = (first.end[:2] - first.start[:2]) / first.length
            offset = np.array([point[:2] - first.start[:2] for point in
                               (first.start, first.end, second.start, second.end)])
            if (first.normal @ second.normal < math.cos(math.radians(3.0)) or
                    np.abs(offset @ first.normal).max() > PLANE_TOLERANCE):
                continue
            places = offset @ along
            low, high = min(places[:2].max(), places[2:].max()), max(places[:2].min(),
                                                                     places[2:].min())
            foot = (np.asarray(position)[:2] - first.start[:2]) @ along
            if high - low < MAX_OBJECT_GAP and \
                    low - MATCH_DISTANCE < foot < high + MATCH_DISTANCE:
                points = (first.start, first.end, second.start, second.end)
                joined = Edge(FREE, points[places.argmin()], points[places.argmax()],
                              max(first, second, key=lambda edge: edge.length).normal)
                return [joined, *(e for e in edges if e is not first and e is not second)]
    return edges


def choose_dock_pose(table, footprint, costmap, dock_min_distance, standoff_distance,
                     max_distance, lateral_offset=0.0):
    """DockPose at the free edge closest to the object that the arm and the robot can reach.

    lateral_offset is only preferred: an obstacle leads to half of it or none on the same edge.
    """
    position = table.object_position
    free = sorted(_join_at_object([edge for edge in table.edges if edge.kind == FREE], position),
                  key=lambda edge: edge.distance(position))
    if not free:
        raise TableError('The table has no free edge')
    rejected = []
    for edge in free:
        for share in (1.0, 0.5, 0.0):
            pose = dock_pose(edge, position, footprint, dock_min_distance, standoff_distance,
                             share * lateral_offset)
            if pose.distance > max_distance:
                reason = f'the arm reaches only {max_distance:.2f} m'
            elif abs(pose.left) > MAX_BESIDE:
                reason = f'the robot would stand {abs(pose.left):.2f} m beside the object'
            elif pose.docked and edge.length < _edge_needed(footprint):
                reason = f'only {edge.length:.2f} m long'
            else:
                reason = costmap.obstacle_in(pose.drive_area(footprint))
            if not reason:
                pose.rejected = rejected
                return pose
        rejected.append(f'edge {edge.distance(position):.3f} m from the object: {reason}')
    raise TableError('No edge in reach: ' + '; '.join(rejected))


def project_line(points, rotation, translation, K, closed=False, near=0.05):
    """Project a polyline into a pinhole camera, cutting off what is behind the camera.

    rotation, translation: pose of the camera optical frame. Returns a list of Nx2 pixel arrays,
    one for each connected visible piece; a closed line gives at most one polygon.
    """
    camera = (np.asarray(points) - translation) @ np.asarray(rotation)
    if closed:
        camera = np.vstack((camera, camera[:1]))
    pieces, piece = [], []
    for a, b in zip(camera[:-1], camera[1:]):
        if a[2] < near and b[2] < near:
            continue
        cut = a + (b - a) * (near - a[2]) / (b[2] - a[2]) if (a[2] < near) != (b[2] < near) \
            else None
        if not piece:
            piece = [cut if a[2] < near else a]
        elif a[2] < near:  # coming back in front of the camera
            if not closed:
                pieces.append(piece)
                piece = []
            piece.append(cut)
        piece.append(cut if b[2] < near else b)
    if piece:
        pieces.append(piece)
    result = []
    for piece in pieces:
        uvw = np.array(piece) @ np.asarray(K).T
        result.append(uvw[:, :2] / uvw[:, 2:])
    return result
