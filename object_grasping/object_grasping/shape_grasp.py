"""Top-down shape-image grasp detection in the tool0 frame (pure numpy/cv2).

The mask-filtered stereo points of an object are transformed into tool0, projected
in parallel onto the tool0 x/y plane and rendered as a grayscale height image
(shape image). Polygon contours of the shape are used to propose grasp candidates:
for every outer contour segment, a perpendicular ray into the shape hits another
contour segment; the midpoint of that ray is a candidate whose direction is the
gripper opening direction. Candidates are scored and the lowest score wins.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ShapeImage:
    image: np.ndarray  # size x size uint8 grayscale height image
    mask: np.ndarray  # size x size bool, pixels with a point or in a filled small gap
    origin_tool: tuple  # (x, y) [m] of the top-left corner of pixel (0, 0) in tool0
    metres_per_pixel: float
    num_points: int

    def pixel_to_tool(self, pixel):
        """Tool0 (x, y) [m] of a shape-image pixel coordinate (u, v)."""
        u, v = pixel
        return (self.origin_tool[0] + (float(u) + 0.5) * self.metres_per_pixel,
                self.origin_tool[1] + (float(v) + 0.5) * self.metres_per_pixel)


@dataclass
class Polygon:
    points: np.ndarray  # Nx2 float (u, v) in shape-image pixels
    is_outer: bool


@dataclass
class GraspCandidate:
    center_tool: tuple  # (x, y) [m] in tool0
    angle_tool: float  # opening direction in the tool0 x/y plane [rad]
    opening: float  # length of the virtual line [m]
    score: float
    score_parts: dict  # angle / center / length penalty components of score
    center_px: tuple  # (u, v) in shape-image pixels
    source_px: np.ndarray  # 2x2 source contour segment in shape-image pixels
    opposite_px: np.ndarray  # 2x2 opposite contour segment in shape-image pixels
    virtual_px: np.ndarray  # 2x2 (midpoint of source, opposite hit) in pixels


@dataclass
class ShapeGraspResult:
    shape: ShapeImage
    polygons: list
    candidates: list
    selected: object = None
    mass_center_tool: tuple = None
    mass_center_px: tuple = None
    rejected_long: int = 0
    contour_mask: object = None  # bool mask the contours were extracted from
    threshold: int = 128  # pixel values below this were ignored for the contour
    close_iterations: int = 2  # morphological closing applied to the contour mask


def build_shape_image(points_tool, size=128, padding_fraction=0.10, height_range=0.03):
    """Render points_tool (Nx3 [m] in tool0) as a ShapeImage seen from above.

    The projection is parallel onto the tool0 x/y plane. The square extent is the
    (padded) bounding box of the points down to the black level, so the aspect
    ratio is preserved. Per
    pixel the highest point (smallest tool0 z, since tool0 +z points down) wins.
    Gray values are absolute heights: white (255) is the top of the object, black
    (0) is height_range [m] below it and lower. The top is the height that 2% of
    the pixels exceed, so single stray points do not shift it. Empty pixels stay
    black.

    A camera pixel can cover more than one shape pixel, which leaves empty rows
    and columns between the points. Such gaps (up to two pixels) take the height
    of their highest neighbour; the outline does not grow.
    """
    points = np.asarray(points_tool, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) == 0:
        raise ValueError('no points in the tool0 object cloud')
    # Points below the black level say nothing about the shape. Left in, stray ones at the
    # mask's border (floor beside a table) would stretch the extent and shrink the object.
    points = points[points[:, 2] <= np.percentile(points[:, 2], 2.0) + float(height_range)]
    xy = points[:, :2]
    low, high = xy.min(axis=0), xy.max(axis=0)
    span = float(max(high[0] - low[0], high[1] - low[1]))
    if span <= 0.0:
        raise ValueError('object points have no extent in the tool0 x/y plane')
    extent = span * (1.0 + 2.0 * float(padding_fraction))
    centre = 0.5 * (low + high)
    origin = centre - extent / 2.0
    metres_per_pixel = extent / int(size)

    uv = (xy - origin) / metres_per_pixel
    us = np.clip(np.floor(uv[:, 0]).astype(int), 0, int(size) - 1)
    vs = np.clip(np.floor(uv[:, 1]).astype(int), 0, int(size) - 1)
    depth = np.full((int(size), int(size)), np.inf)
    np.minimum.at(depth, (vs, us), points[:, 2])
    hit = np.isfinite(depth)
    z_top = np.percentile(depth[hit], 2.0)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(hit.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    gaps = mask & ~hit
    depth[gaps] = cv2.erode(depth, kernel)[gaps]  # smallest z of the 3x3 neighbourhood

    image = np.zeros((int(size), int(size)), dtype=np.uint8)
    scaled = np.clip(1.0 - (depth[mask] - z_top) / float(height_range), 0.0, 1.0)
    image[mask] = np.round(scaled * 255.0).astype(np.uint8)
    return ShapeImage(image=image, mask=mask, origin_tool=(float(origin[0]), float(origin[1])),
                      metres_per_pixel=float(metres_per_pixel), num_points=int(len(points)))


def threshold_mask(shape, threshold=128):
    """Bool mask of shape pixels at or above threshold (ignored for contours below it).

    A threshold of 0 (or None) keeps every pixel that received a point.
    """
    if threshold is None or int(threshold) <= 0:
        return np.asarray(shape.mask, dtype=bool)
    return np.asarray(shape.image) >= int(threshold)


def close_shape_gaps(mask, iterations=2):
    """Close small gaps in a bool shape mask with morphological closing.

    Sparse stereo clouds (e.g. on small objects) can leave 1-2 pixel holes
    between neighbouring shape pixels; a 3x3 closing (dilate, then erode)
    bridges those gaps and fills pinholes while approximately restoring the
    outer boundary. Real holes much larger than the kernel (e.g. the centre
    of a tape roll) are preserved. An iterations value of 0 (or None) returns
    the mask unchanged.
    """
    closed = np.asarray(mask, dtype=bool)
    if iterations is None or int(iterations) <= 0 or not closed.any():
        return closed.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    result = cv2.morphologyEx(
        closed.astype(np.uint8), cv2.MORPH_CLOSE, kernel,
        iterations=int(iterations))
    return result.astype(bool)


# Revolute joints only: the prismatic slider travels in metres, not degrees.
def joint_movement_degrees(current_joints, target_joints):
    """Summed absolute revolute-joint change [deg] between two joint dicts."""
    total = 0.0
    for name, target in (target_joints or {}).items():
        if 'slider' in name or name not in (current_joints or {}):
            continue
        total += abs(math.degrees(float(target) - float(current_joints[name])))
    return total


def joint_movement_cost(current_joints, target_joints, weight=0.25):
    """(cost, degrees): weight cost points per degree of summed joint movement."""
    degrees = joint_movement_degrees(current_joints, target_joints)
    return float(weight) * degrees, degrees


def extract_contours(shape_mask, epsilon_fraction=0.02, min_area_px=4.0):
    """Polygon contours of a bool shape mask, outer first-class, holes as inner.

    epsilon_fraction is the approxPolyDP precision as a fraction of each
    contour's perimeter (larger = coarser polygon, fewer and longer segments).
    """
    mask = np.asarray(shape_mask, dtype=np.uint8)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    hierarchy = hierarchy[0]
    polygons = []
    for i, contour in enumerate(contours):
        if len(contour) < 3 or cv2.contourArea(contour) < float(min_area_px):
            continue
        epsilon = float(epsilon_fraction) * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2).astype(np.float64)
        if len(approx) < 3:
            continue
        polygons.append(Polygon(points=approx, is_outer=int(hierarchy[i][3]) == -1))
    return polygons


def _segment_intersection_t(mid, direction, a, b):
    """t >= 0 where ray mid + t*direction hits segment a->b, else None."""
    edge = b - a
    denom = direction[0] * edge[1] - direction[1] * edge[0]
    if abs(denom) < 1e-12:
        return None
    rel = a - mid
    t = (rel[0] * edge[1] - rel[1] * edge[0]) / denom
    s = (rel[0] * direction[1] - rel[1] * direction[0]) / denom
    if t > 1e-6 and -1e-9 <= s <= 1.0 + 1e-9:
        return float(t)
    return None


def _segments(polygons):
    for poly_index, polygon in enumerate(polygons):
        points = polygon.points
        for seg_index in range(len(points)):
            yield poly_index, seg_index, points[seg_index], points[(seg_index + 1) % len(points)]


def generate_candidates(shape, polygons, max_opening=0.045, contour_mask=None,
                        center_weight=1.0):
    """Grasp candidates from outer contour segments of a ShapeImage.

    Lower score is better; see score_parts for the components ('joint' is filled
    in later by the pipeline, which knows the arm's current joint positions).
    The mass centre is taken over contour_mask (the thresholded shape) if given.
    center_weight is the score penalty per millimetre from that centre.
    """
    centre_mask = shape.mask if contour_mask is None else np.asarray(contour_mask, dtype=bool)
    if not centre_mask.any():
        raise ValueError('shape image is empty')
    vs, us = np.nonzero(centre_mask)
    mass_center_px = (float(us.mean()), float(vs.mean()))
    mass_center_tool = shape.pixel_to_tool(mass_center_px)
    scale = shape.metres_per_pixel
    all_segments = list(_segments(polygons))

    candidates = []
    rejected_long = 0
    for poly_index, seg_index, a, b in all_segments:
        if not polygons[poly_index].is_outer:
            continue
        segment = b - a
        length = float(np.linalg.norm(segment))
        if length < 1e-9:
            continue
        mid = 0.5 * (a + b)
        normal = np.array([-segment[1], segment[0]]) / length
        # The inward normal points into this outer polygon.
        outer = polygons[poly_index].points.astype(np.float32)
        if cv2.pointPolygonTest(outer, tuple(mid + normal), False) < 0:
            normal = -normal

        best = None
        for other_poly, other_seg, c, d in all_segments:
            shares_endpoint = any(
                np.array_equal(p, q) for p in (c, d) for q in (a, b))
            if other_poly == poly_index and (other_seg == seg_index or shares_endpoint):
                continue
            t = _segment_intersection_t(mid, normal, c, d)
            if t is not None and (best is None or t < best[0]):
                best = (t, np.array([c, d]))
        if best is None:
            continue
        hit = mid + best[0] * normal
        opening = float(best[0] * scale)
        if opening > float(max_opening):
            rejected_long += 1
            continue

        center_px = tuple(0.5 * (mid + hit))
        center_tool = shape.pixel_to_tool(center_px)
        angle_tool = math.atan2(float(hit[1] - mid[1]), float(hit[0] - mid[0]))

        opposite = best[1][1] - best[1][0]
        opposite_len = float(np.linalg.norm(opposite))
        if opposite_len > 1e-9:
            cos = abs(float(np.dot(opposite / opposite_len, normal)))
            angle_between = math.degrees(math.acos(min(1.0, cos)))
        else:
            angle_between = 0.0
        angle_cost = abs(angle_between - 90.0)
        center_mm = math.hypot(center_tool[0] - mass_center_tool[0],
                               center_tool[1] - mass_center_tool[1]) * 1000.0
        center_cost = center_weight * center_mm
        shorter_mm = min(length, opposite_len) * scale * 1000.0
        length_cost = float(2.0 * max(0.0, 20.0 - shorter_mm))
        score = angle_cost + center_cost + length_cost
        candidates.append(GraspCandidate(
            center_tool=center_tool, angle_tool=angle_tool, opening=opening,
            score=float(score),
            score_parts={'angle': float(angle_cost), 'center': center_cost,
                         'length': length_cost, 'joint': 0.0, 'joint_deg': 0.0,
                         'shorter_mm': float(shorter_mm),
                         'opposite_angle': float(angle_between)},
            center_px=center_px,
            source_px=np.array([a, b]), opposite_px=np.array(best[1]),
            virtual_px=np.array([mid, hit])))

    candidates.sort(key=lambda c: (c.score, c.opening))
    return ShapeGraspResult(
        shape=shape, polygons=polygons, candidates=candidates,
        selected=candidates[0] if candidates else None,
        mass_center_tool=mass_center_tool, mass_center_px=mass_center_px,
        rejected_long=rejected_long,
        contour_mask=None if contour_mask is None else np.asarray(contour_mask, dtype=bool))


def detect_shape_grasp(points_tool, size=128, epsilon_fraction=0.02, max_opening=0.045,
                       padding_fraction=0.10, threshold=128, close_iterations=2,
                       center_weight=1.0, height_range=0.03):
    """Full shape pipeline: tool0 points -> scored grasp candidates.

    Only shape-image pixels with a value >= threshold are considered for the
    contours (and the mass centre); lower (farther / lower) pixels are ignored.
    Small gaps between the remaining pixels are closed morphologically
    (close_iterations 3x3 closings, 0 disables) so sparse clouds on small
    objects still yield one solid silhouette; the height image itself and the
    underlying points are left unchanged.
    """
    shape = build_shape_image(points_tool, size=size, padding_fraction=padding_fraction,
                              height_range=height_range)
    mask = threshold_mask(shape, threshold)
    if not mask.any():
        raise ValueError(f'no shape pixels at or above the pixel threshold {int(threshold)}')
    mask = close_shape_gaps(mask, iterations=close_iterations)
    polygons = extract_contours(mask, epsilon_fraction=epsilon_fraction)
    if not any(p.is_outer for p in polygons):
        raise ValueError(
            f'no outer contour in the shape image at pixel threshold {int(threshold)}')
    result = generate_candidates(shape, polygons, max_opening=max_opening, contour_mask=mask,
                                 center_weight=center_weight)
    result.threshold = int(threshold) if threshold is not None else 0
    result.close_iterations = int(close_iterations) if close_iterations is not None else 0
    return result
