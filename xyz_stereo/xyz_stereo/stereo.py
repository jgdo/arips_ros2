"""OpenCV stereo reconstruction, independent of ROS.

`StereoReconstructor` rectifies and runs SGBM; it needs a mostly sideways
baseline. `MotionStereoReconstructor` triangulates dense optical flow and also
works for motion along the viewing direction, where rectification fails.
"""

import cv2
import numpy as np


def rotation_from_xyzw(quaternion):
    """Convert a TF quaternion to a target-from-source rotation matrix."""
    q = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Invalid TF quaternion")
    x, y, z, w = q / norm
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


class StereoReconstructor:
    def __init__(
        self, size, left_k, left_d, right_k, right_d, rotation, translation,
        *, num_disparities=64, block_size=5, max_depth=30.0, alpha=0.0,
    ):
        if num_disparities <= 0 or num_disparities % 16:
            raise ValueError("num_disparities must be a positive multiple of 16")
        if block_size < 1 or block_size > 255 or block_size % 2 == 0:
            raise ValueError("block_size must be odd and between 1 and 255")
        if not np.isfinite(max_depth) or max_depth <= 0:
            raise ValueError("max_depth must be finite and positive")
        if not 0 <= alpha <= 1:
            raise ValueError("rectification_alpha must be between 0 and 1")
        if not np.isfinite(translation).all() or np.linalg.norm(translation) < 1e-9:
            raise ValueError("Stereo requires a finite, nonzero baseline")
        self.width, self.height = size
        self.max_depth = max_depth
        self.r1, r2, p1, p2, self.q, roi1, roi2 = cv2.stereoRectify(
            left_k, left_d, right_k, right_d, size, rotation,
            np.asarray(translation, dtype=np.float64).reshape(3, 1),
            flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha,
        )
        if not all(np.isfinite(m).all() for m in (self.r1, r2, p1, p2, self.q)):
            raise ValueError("Rectification is degenerate; check calibration and camera overlap")
        self.vertical = abs(p2[1, 3]) > abs(p2[0, 3])
        axis = int(self.vertical)
        # SGBM searches positive horizontal disparity. Normalize axis and sign
        # for matching, then undo both before using the original OpenCV Q.
        self.flip = p2[axis, 3] > 0
        roi = cv2.getValidDisparityROI(
            self._matcher_roi(roi1), self._matcher_roi(roi2),
            0, num_disparities, block_size,
        )
        x, y, w, h = roi
        if w <= 0 or h <= 0:
            raise ValueError(
                "No valid matching ROI: check camera overlap and rectification, "
                "or reduce num_disparities for small images"
            )
        shape = (self.width, self.height) if self.vertical else (self.height, self.width)
        self.valid_roi = np.zeros(shape, dtype=bool)
        self.valid_roi[y:y+h, x:x+w] = True
        self.left_map = cv2.initUndistortRectifyMap(
            left_k, left_d, self.r1, p1, size, cv2.CV_16SC2,
        )
        self.right_map = cv2.initUndistortRectifyMap(
            right_k, right_d, r2, p2, size, cv2.CV_16SC2,
        )
        self.matcher = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=num_disparities, blockSize=block_size,
            P1=8 * block_size**2, P2=32 * block_size**2, uniquenessRatio=10,
            disp12MaxDiff=1, speckleWindowSize=50, speckleRange=2,
        )

    def _matcher_roi(self, roi):
        x, y, w, h = roi
        width = self.width
        if self.vertical:
            x, y, w, h = y, x, h, w
            width = self.height
        return (width - x - w if self.flip else x, y, w, h)

    def _matcher_image(self, image, maps):
        rectified = cv2.remap(image, *maps, interpolation=cv2.INTER_LINEAR)
        if self.vertical:
            rectified = rectified.T
        if self.flip:
            rectified = rectified[:, ::-1]
        return np.ascontiguousarray(rectified)

    def reconstruct(self, left, right, colors=None):
        """Points in the left frame; with `colors` (HxWxC, aligned with `left`)
        also return one color row per point."""
        shape = (self.height, self.width)
        if any(im.shape != shape or im.dtype != np.uint8 for im in (left, right)):
            raise ValueError("Both input images must be mono8 and match the calibrated size")
        if colors is not None and colors.shape[:2] != shape:
            raise ValueError("Color image must match the calibrated size")
        fixed = self.matcher.compute(
            self._matcher_image(left, self.left_map),
            self._matcher_image(right, self.right_map),
        )
        valid = (fixed > 0) & self.valid_roi
        disparity = fixed.astype(np.float32) / 16.0
        if self.flip:
            disparity = -disparity[:, ::-1]
            valid = valid[:, ::-1]
        if self.vertical:
            disparity, valid = disparity.T, valid.T
        rectified = cv2.reprojectImageTo3D(np.ascontiguousarray(disparity), self.q)
        valid &= np.isfinite(rectified).all(axis=2)
        # Row vectors: multiplying by R1 applies inverse rectification.
        points = rectified[valid] @ self.r1
        keep = (points[:, 2] > 0) & (points[:, 2] <= self.max_depth)
        points = points[keep].astype("<f4")
        if colors is None:
            return points
        # Disparity lives on the rectified left grid, so sample colors there too.
        rectified_colors = cv2.remap(colors, *self.left_map, interpolation=cv2.INTER_LINEAR)
        return points, rectified_colors[valid][keep]


def _fit_plane(points, rng, iterations=200):
    """RANSAC plane n @ p = d with unit n and d > 0, or None."""
    if len(points) < 100:
        return None
    tolerance = 0.025 * np.median(points[:, 2])
    best = None
    for _ in range(iterations):
        sample = points[rng.integers(len(points), size=3)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-12:
            continue
        normal /= norm
        inliers = np.abs(points @ normal - normal @ sample[0]) < tolerance
        if best is None or inliers.sum() > best.sum():
            best = inliers
    if best is None or best.sum() < 50:
        return None
    center = points[best].mean(axis=0)
    normal = np.linalg.svd(points[best] - center, full_matrices=False)[2][2]
    distance = normal @ center
    return (-normal, -distance) if distance < 0 else (normal, distance)


class MotionStereoReconstructor:
    """Triangulate dense optical flow between two undistorted views.

    Both views share the pinhole intrinsics `k`; `translation` is T in
    p_second = p_first + T (no relative rotation). The second image is
    pre-warped with the homography of a dominant scene plane, estimated from a
    first pass, so the flow only has to recover the residual parallax.
    """

    def __init__(
        self, size, k, translation, *, max_depth=30.0, min_parallax_deg=1.0,
        consistency_px=1.0, plane_iterations=2,
    ):
        translation = np.asarray(translation, dtype=np.float64).reshape(3)
        if not np.isfinite(translation).all() or np.linalg.norm(translation) < 1e-9:
            raise ValueError("Stereo requires a finite, nonzero baseline")
        if not np.isfinite(max_depth) or max_depth <= 0:
            raise ValueError("max_depth must be finite and positive")
        self.width, self.height = size
        self.k = np.asarray(k, dtype=np.float64)
        self.k_inv = np.linalg.inv(self.k)
        self.t = translation
        self.max_depth = max_depth
        self.min_cos = np.cos(np.radians(min_parallax_deg))
        self.consistency = consistency_px
        self.plane_iterations = plane_iterations
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        u, v = np.meshgrid(np.arange(self.width, dtype=np.float32),
                           np.arange(self.height, dtype=np.float32))
        self.u, self.v = u, v
        self.rays = np.stack([u, v, np.ones_like(u)], axis=-1) @ self.k_inv.T

    def _pass(self, first, second, homography):
        warped = cv2.warpPerspective(
            second, homography, (self.width, self.height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        )
        forward = self.flow.calc(first, warped, None)
        backward = self.flow.calc(warped, first, None)
        x, y = self.u + forward[..., 0], self.v + forward[..., 1]
        back = cv2.remap(backward, x, y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        valid = np.linalg.norm(forward + back, axis=2) < self.consistency
        valid &= (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)
        r1 = self.rays
        r2 = np.stack([x, y, np.ones_like(x)], axis=-1) @ (self.k_inv @ homography).T
        # Midpoint of closest approach between rays s*r1 and t*r2 - T.
        a11, a12, a22 = (r1 * r1).sum(-1), -(r1 * r2).sum(-1), (r2 * r2).sum(-1)
        b1, b2 = -(r1 @ self.t), r2 @ self.t
        with np.errstate(divide="ignore", invalid="ignore"):
            det = a11 * a22 - a12 * a12
            s = (b1 * a22 - a12 * b2) / det
            t = (a11 * b2 - a12 * b1) / det
            cos = -a12 / np.sqrt(a11 * a22)
        points = (s[..., None] * r1 + t[..., None] * r2 - self.t) / 2
        valid &= (s > 0) & (t > 0) & (cos < self.min_cos)
        valid &= (points[..., 2] > 0) & (points[..., 2] <= self.max_depth)
        valid &= np.isfinite(points).all(axis=-1)
        return points[valid], valid

    def _plane_homography(self, normal, distance):
        return self.k @ (np.eye(3) + np.outer(self.t, normal) / distance) @ self.k_inv

    def reconstruct(self, first, second, colors=None):
        """Points in the first frame; with `colors` (HxWxC, aligned with `first`)
        also return one color row per point."""
        shape = (self.height, self.width)
        if any(im.shape != shape or im.dtype != np.uint8 for im in (first, second)):
            raise ValueError("Both input images must be mono8 and match the calibrated size")
        if colors is not None and colors.shape[:2] != shape:
            raise ValueError("Color image must match the calibrated size")
        points, valid = self._pass(first, second, np.eye(3))
        rng = np.random.default_rng(0)
        for _ in range(self.plane_iterations):
            plane = _fit_plane(points, rng)
            if plane is None:
                break
            refined, refined_valid = self._pass(first, second, self._plane_homography(*plane))
            if len(refined) < len(points):
                break
            points, valid = refined, refined_valid
        points = points.astype("<f4")
        return points if colors is None else (points, colors[valid])
