"""Pure numpy geometry: object mask + depth map -> 3D points -> grasp targets."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class GraspTargets:
    preliminary: np.ndarray  # xyz [m] in the base frame
    pre_grasp: np.ndarray  # xyz [m] in the base frame (effective, may be lowered)
    num_points: int
    pre_grasp_requested: object = None  # pre-grasp xyz originally requested
    height_lowered: bool = False  # pre_grasp was lowered due to the slider limit


def mask_to_points(mask, depth_m, K, crop_offset=(0, 0), min_depth=0.1, max_depth=5.0):
    """Back-project the pixels of a crop mask to 3D points in the camera optical frame.

    mask: HxW bool array in crop coordinates.
    depth_m: depth image of the full camera image [m], registered to the image the crop was
        taken from (same resolution and intrinsics K).
    crop_offset: (x, y) of the crop's top-left corner in the full image.
    Pixels with invalid depth (0, NaN, outside [min_depth, max_depth]) are dropped.
    """
    vs, us = np.nonzero(mask)
    us = us + int(crop_offset[0])
    vs = vs + int(crop_offset[1])
    inside = (us >= 0) & (us < depth_m.shape[1]) & (vs >= 0) & (vs < depth_m.shape[0])
    us, vs = us[inside], vs[inside]
    z = depth_m[vs, us].astype(np.float64)
    valid = np.isfinite(z) & (z >= min_depth) & (z <= max_depth)
    us, vs, z = us[valid], vs[valid], z[valid]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x = (us - cx) * z / fx
    y = (vs - cy) * z / fy
    return np.column_stack((x, y, z))


def object_window(position, K, half_size, width, height):
    """Square crop (x, y, w, h) of an image around a position in its camera optical frame.

    It reaches half_size [m] to each side at the depth of the position and ends at the image
    border. None if the position itself is not in the image.
    """
    x, y, z = position
    if z <= 0:
        return None
    u, v = K[0, 0] * x / z + K[0, 2], K[1, 1] * y / z + K[1, 2]
    if not (0 <= u < width and 0 <= v < height):
        return None
    half = K[0, 0] * half_size / z
    x0, y0 = max(0, round(u - half)), max(0, round(v - half))
    return x0, y0, min(width, round(u + half)) - x0, min(height, round(v + half)) - y0


def depth_to_meters(depth):
    """Convert a 16UC1 depth image in mm (or a 32FC1 image in m) to float meters."""
    if depth.dtype == np.uint16:
        return depth.astype(np.float32) * 0.001
    return depth.astype(np.float32)


def quaternion_to_matrix(x, y, z, w):
    n = x * x + y * y + z * z + w * w
    s = 2.0 / n if n > 0 else 0.0
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


def transform_points(points, rotation, translation):
    """Apply p' = R p + t to Nx3 points."""
    return points @ np.asarray(rotation).T + np.asarray(translation)


def compute_grasp_targets(points_base, z_percentile=95.0, pregrasp_offset=0.10):
    """Preliminary object position and the pre-grasp tool position above it.

    xy is the mean of the points, z the given percentile of their heights (the top of the
    object); the pre-grasp position is pregrasp_offset above the preliminary one.
    """
    if len(points_base) == 0:
        raise ValueError('no valid 3D points in the object mask')
    preliminary = np.array([
        points_base[:, 0].mean(),
        points_base[:, 1].mean(),
        np.percentile(points_base[:, 2], z_percentile),
    ])
    pre_grasp = preliminary + np.array([0.0, 0.0, pregrasp_offset])
    return GraspTargets(preliminary, pre_grasp, len(points_base))


@dataclass
class PickPose:
    position: np.ndarray  # xyz [m] in the base frame
    yaw: float  # tool yaw [rad] in the base frame, tool x along the gripper opening
    num_points: int  # object cloud points z was taken from
    near_center: bool  # False if z comes from the whole object (no points near the center)


def points_in_mask(points, camera_rotation, camera_translation, K, mask):
    """Points of a base frame cloud that project into a camera image mask."""
    camera = (points - np.asarray(camera_translation)) @ np.asarray(camera_rotation)
    front = camera[:, 2] > 1e-3
    uv = camera[front] @ K.T
    u = np.floor(uv[:, 0] / uv[:, 2] + 0.5).astype(int)
    v = np.floor(uv[:, 1] / uv[:, 2] + 0.5).astype(int)
    h, w = mask.shape
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    hit = np.zeros(len(u), dtype=bool)
    hit[inside] = mask[v[inside], u[inside]]
    return points[front][hit]


def pixel_ray(pixel, K):
    """Unit direction (camera optical frame) of the ray through a pixel of a pinhole camera."""
    direction = np.array([(pixel[0] - K[0, 2]) / K[0, 0], (pixel[1] - K[1, 2]) / K[1, 1], 1.0])
    return direction / np.linalg.norm(direction)


def ray_at_height(origin, direction, z):
    """Point of the ray origin + s * direction at height z."""
    if abs(direction[2]) < 1e-6:
        raise ValueError('the grasp ray is horizontal')
    return origin + (z - origin[2]) / direction[2] * direction


def points_near_ray(points, origin, direction, radius):
    """Points in front of the camera within radius of the ray."""
    relative = points - origin
    along = relative @ direction
    distance = np.linalg.norm(relative - np.outer(along, direction), axis=1)
    return points[(along > 0) & (distance <= radius)]


def closest_yaw(yaw, reference):
    """yaw or yaw + pi (a parallel gripper is symmetric), whichever is closer to reference."""
    yaw = reference + math.remainder(yaw - reference, math.pi)
    return math.atan2(math.sin(yaw), math.cos(yaw))


def compute_shape_pick_pose(points_base, points_tool, tool_rotation, tool_translation,
                            center_tool, angle_tool, reference_yaw, radius=0.02,
                            z_percentile=95.0, min_points=10):
    """Pick pose from a shape-image grasp candidate given in the tool0 x/y plane.

    points_base / points_tool: the same object points in base and in tool0.
    tool_rotation / tool_translation: tool0 in the base frame. center_tool is
    (x, y) [m] in tool0, angle_tool the opening direction in the tool0 x/y
    plane. xy is the candidate transformed to base, z the given percentile of
    the base heights of object points within radius (in tool0 x/y) of the
    candidate, or of all object points if too few are near it. The yaw aligns
    the opening direction in base, picking the side closer to reference_yaw.
    """
    points_base = np.asarray(points_base, dtype=np.float64)
    points_tool = np.asarray(points_tool, dtype=np.float64)
    if len(points_base) == 0 or len(points_base) != len(points_tool):
        raise ValueError('no object points for the shape pick pose')
    rotation = np.asarray(tool_rotation, dtype=np.float64)
    origin = np.asarray(tool_translation, dtype=np.float64)
    centre = np.asarray(center_tool, dtype=np.float64)
    near = np.linalg.norm(points_tool[:, :2] - centre, axis=1) <= radius
    near_center = int(near.sum()) >= min_points
    heights = points_base[near] if near_center else points_base
    z = float(np.percentile(heights[:, 2], z_percentile))
    position = origin + rotation @ np.array([centre[0], centre[1], 0.0])
    position = np.array([position[0], position[1], z])
    direction = rotation @ np.array([math.cos(angle_tool), math.sin(angle_tool), 0.0])
    yaw = closest_yaw(math.atan2(direction[1], direction[0]), reference_yaw)
    return PickPose(position, yaw, int(len(heights)), near_center)


def compute_pick_pose(points_base, camera_rotation, camera_translation, K, mask, center, angle,
                      reference_yaw, radius=0.02, z_percentile=95.0, min_points=10):
    """Pick pose from a cloud and a 2D grasp in the image of a camera at a known pose.

    points_base: Nx3 cloud in the base frame. camera_rotation/translation: camera optical
    frame in the base frame. mask: object mask in the image with intrinsics K. center, angle:
    grasp center [px] and opening direction [rad] in that image. z is the given percentile of
    the heights of the object points (cloud points projecting into the mask) within radius of
    the ray through the center, or of all object points if too few are near it. xy is that ray
    at height z. The yaw aligns the opening direction projected to height z, picking the side
    closer to reference_yaw.
    """
    rotation = np.asarray(camera_rotation)
    origin = np.asarray(camera_translation, dtype=np.float64)
    ray = rotation @ pixel_ray(center, K)
    on_object = points_in_mask(points_base, rotation, origin, K, mask)
    if len(on_object) < min_points:
        raise ValueError(f'only {len(on_object)} cloud points on the object')
    near = points_near_ray(on_object, origin, ray, radius)
    near_center = len(near) >= min_points
    if not near_center:
        near = on_object
    z = np.percentile(near[:, 2], z_percentile)
    position = ray_at_height(origin, ray, z)
    step = 10.0 * np.array([math.cos(angle), math.sin(angle)])
    ends = [ray_at_height(origin, rotation @ pixel_ray(np.asarray(center) + s * step, K), z)
            for s in (-1.0, 1.0)]
    opening = ends[1] - ends[0]
    yaw = closest_yaw(math.atan2(opening[1], opening[0]), reference_yaw)
    return PickPose(position, yaw, len(near), near_center)
