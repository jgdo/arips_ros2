"""Two-view reconstruction from one moving pinhole camera, independent of ROS.

`reconstruct` takes two undistorted views and the measured relative pose
`x2 = r @ x1 + t`. It first matches the views with dense optical flow, uses the
matches to correct the pose (its baseline length is kept: images cannot observe
scale), and then computes depth either by triangulating the flow (`flow`,
`raft`) or by rectified stereo matching (`sgbm`, `s2m2`).
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

METHODS = ("s2m2", "raft", "sgbm", "flow")
LEARNED = ("s2m2", "raft")
POSE_MATCHES = 4000  # sampled for the pose fit; more only costs time
BOOTSTRAP_DISTANCES = (0.1, 0.15, 0.22, 0.33, 0.5, 0.75, 1.1, 1.7, 2.5)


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


def _skew(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def _pixel_grid(size, dtype=np.float64):
    width, height = size
    return np.meshgrid(np.arange(width, dtype=dtype), np.arange(height, dtype=dtype))


def _rays(k, size):
    u, v = _pixel_grid(size)
    return np.stack([u, v, np.ones_like(u)], axis=-1) @ np.linalg.inv(k).T


def _ray_residual(k_inv, r, t, y1, y2):
    """Epipolar residual in pixels of matches given as rays y = k_inv @ (u, v, 1)."""
    ax, ay, az = (y1 @ r.T).T
    # t x a, the epipolar line of y1 in ray coordinates. Written out per
    # component: this runs in the pose fit's inner loop.
    lx, ly, lz = t[1] * az - t[2] * ay, t[2] * ax - t[0] * az, t[0] * ay - t[1] * ax
    (m00, m01), (m10, m11), (m20, m21) = k_inv[:, :2]
    return (lx * y2[:, 0] + ly * y2[:, 1] + lz * y2[:, 2]) / np.hypot(
        lx * m00 + ly * m10 + lz * m20, lx * m01 + ly * m11 + lz * m21)


def epipolar_residual(k, r, t, x1, x2):
    """Signed distance in pixels of x2 (Nx2) from the epipolar lines of x1 (Nx2)."""
    k_inv = np.linalg.inv(k)
    ones = np.ones(len(x1))
    return _ray_residual(k_inv, r, t, np.c_[x1, ones] @ k_inv.T, np.c_[x2, ones] @ k_inv.T)


def _soft_l1(residual, scale):
    """Residuals whose squares are the soft-L1 cost of `residual`."""
    return np.sign(residual) * scale * np.sqrt(
        2 * (np.sqrt(1 + (residual / scale) ** 2) - 1))


def refine_pose(k, r, t, x1, x2, *, prior=0.01, rotation_sigma_deg=0.5, pan_sigma_deg=0.05,
                position_sigma=0.0015, robust_px=0.5):
    """Correct the measured pose so matches x1 -> x2 satisfy the epipolar constraint.

    Rotation and baseline direction are free, the baseline length is kept. A
    one-sigma deviation from the measured pose costs as much as `prior` px^2
    of mean squared residual, which keeps unobservable directions in place.
    Rotating about the image axis perpendicular to the baseline ("pan") moves
    matches along their epipolar lines: the matches barely see it, but it
    shifts all disparities and so the depth scale. Fitting it lets image noise
    move a table by centimetres between nearly identical pairs, so it follows
    the measured pose (`pan_sigma_deg`).
    """
    t = np.asarray(t, dtype=np.float64)
    length = np.linalg.norm(t)
    direction_sigma = np.degrees(np.arctan2(position_sigma, length))
    # Baseline, pan axis and the third axis, in second camera coordinates.
    e1 = t / length
    e2 = np.cross([0.0, 0.0, 1.0] if abs(e1[2]) < 0.9 else [1.0, 0.0, 0.0], e1)
    e2 /= np.linalg.norm(e2)
    axes = np.stack([e1, e2, np.cross(e1, e2)])
    sigma = np.array([rotation_sigma_deg, pan_sigma_deg, rotation_sigma_deg,
                      direction_sigma, direction_sigma])

    def pose(p):
        # p[3:] turn the baseline about the pan and the third axis.
        return (cv2.Rodrigues(axes.T @ p[:3])[0] @ r,
                cv2.Rodrigues(axes[1] * p[3] + axes[2] * p[4])[0] @ t)

    k_inv = np.linalg.inv(k)
    ones = np.ones(len(x1))
    y1, y2 = np.c_[x1, ones] @ k_inv.T, np.c_[x2, ones] @ k_inv.T

    def cost(p):
        # Only the matches are robust: a robust loss on the prior would let
        # outliers drag unobservable directions far from the measured pose.
        return np.r_[_soft_l1(_ray_residual(k_inv, *pose(p), y1, y2), robust_px),
                     np.sqrt(len(x1) * prior) * np.degrees(p) / sigma]

    return pose(least_squares(cost, np.zeros(5)).x)


def triangulate(k, r, t, flow):
    """Per pixel of the first view: depth along its optical axis (nan behind a
    camera), epipolar residual of the match in pixels and parallax in degrees."""
    height, width = flow.shape[:2]
    k_inv = np.linalg.inv(k)
    u, v = _pixel_grid((width, height))
    x1 = np.stack([u, v, np.ones_like(u)], axis=-1)
    x2 = np.stack([u + flow[..., 0], v + flow[..., 1], np.ones_like(u)], axis=-1)
    a = x1 @ (r @ k_inv).T  # first ray in second camera coordinates, starting at t
    b = x2 @ k_inv.T        # second ray
    # Closest approach of z1 * a + t and z2 * b.
    aa, ab, bb = (a * a).sum(-1), (a * b).sum(-1), (b * b).sum(-1)
    at, bt = a @ t, b @ t
    with np.errstate(divide="ignore", invalid="ignore"):
        det = aa * bb - ab * ab
        z1 = (ab * bt - bb * at) / det
        z2 = (aa * bt - ab * at) / det
        parallax = np.degrees(np.arccos(np.clip(ab / np.sqrt(aa * bb), -1, 1)))
        lines = x1 @ (k_inv.T @ _skew(t) @ r @ k_inv).T
        residual = (lines * x2).sum(-1) / np.linalg.norm(lines[..., :2], axis=-1)
    return np.where((z1 > 0) & (z2 > 0), z1, np.nan), residual, parallax


def forward_backward_error(forward, backward):
    """Mismatch in pixels of a flow and its reverse; nan where it leaves the image."""
    height, width = forward.shape[:2]
    u, v = _pixel_grid((width, height), np.float32)
    x, y = u + forward[..., 0], v + forward[..., 1]
    back = cv2.remap(backward, x, y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    error = np.linalg.norm(forward + back, axis=2)
    error[~((x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1))] = np.nan
    return error


def dis_flow(first, second, homography=None):
    """Classical dense flow first -> second (mono8) and its forward-backward error.

    With `homography` (first -> second pixels of a dominant plane) the second
    image is pre-warped, so the flow only has to find the residual parallax.
    """
    height, width = first.shape
    h = np.eye(3) if homography is None else homography
    warped = cv2.warpPerspective(second, h, (width, height),
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    forward, backward = dis.calc(first, warped, None), dis.calc(warped, first, None)
    error = forward_backward_error(forward, backward)
    u, v = _pixel_grid((width, height), np.float32)
    p = np.stack([u + forward[..., 0], v + forward[..., 1], np.ones_like(u)], axis=-1) @ h.T
    flow = np.stack([p[..., 0] / p[..., 2] - u, p[..., 1] / p[..., 2] - v], axis=-1)
    x, y = u + flow[..., 0], v + flow[..., 1]
    error[~((x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1))] = np.nan
    return flow.astype(np.float32), error


def _fit_plane(points, rng, iterations=200):
    """RANSAC plane n @ p = d, or None."""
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
    return normal, normal @ center


class Rectification:
    """Rotate both views so that matches share an image row.

    The first view always becomes the left image (positive disparity), so the
    rectified images may be rotated in-plane, e.g. upside down after a move to
    the left. Motion close to the viewing direction cannot be rectified.
    `canvas` (width, height) fixes the size of the rectified images, which are
    scaled to fit; otherwise they keep the focal length and get the size they need.
    """

    def __init__(self, k, r, t, size, *, canvas=None, max_stretch=1.5,
                 max_forward_deg=50.0, multiple=32):
        width, height = size
        self.size = size
        center = -r.T @ t  # second camera centre in first camera coordinates
        self.baseline = np.linalg.norm(center)
        e1 = center / self.baseline
        axis = np.array([0, 0, 1.0]) + r.T @ np.array([0, 0, 1.0])
        self.forward_deg = np.degrees(np.arcsin(min(abs(e1 @ axis) / np.linalg.norm(axis), 1.0)))
        if self.forward_deg > max_forward_deg:
            raise ValueError(
                f"Camera moved {self.forward_deg:.0f} deg off sideways, too close to the "
                "viewing direction to rectify"
            )
        e2 = np.cross(axis, e1)
        e2 /= np.linalg.norm(e2)
        self.r1 = np.stack([e1, e2, np.cross(e1, e2)])  # rectified-from-first
        k_inv = np.linalg.inv(k)
        self.axis = self.r1[2] @ k_inv  # rectified optical axis @ ray of pixel (u, v, 1)
        corners = np.array([[0, 0, 1], [width - 1, 0, 1], [width - 1, height - 1, 1],
                            [0, height - 1, 1]], dtype=np.float64).T

        def footprints(focal):
            k_rect = np.diag([focal[0], focal[1], 1.0])
            homographies = k_rect @ self.r1 @ k_inv, k_rect @ self.r1 @ r.T @ k_inv
            projected = [h @ corners for h in homographies]
            if any((p[2] <= 0).any() for p in projected):
                raise ValueError("Camera motion is too close to the viewing direction to rectify")
            return homographies, [p[:2] / p[2] for p in projected]

        def canvas_of(focal):
            # The first view, plus what the second view sees further left, where
            # the matches of the first view's left edge are (disparity > 0).
            homographies, (box1, box2) = footprints(focal)
            low = np.floor([min(box1[0].min(), box2[0].min()), box1[1].min()])
            return homographies, low, np.ceil(box1.max(axis=1)) - low + 1

        native = float(max(k[0, 0], k[1, 1]))
        self.focal = np.array([native, native])  # of the rectified images, along x and y
        if canvas is None:
            (h1, h2), low, extent = canvas_of(self.focal)
            self.width, self.height = (int(np.ceil(e / multiple) * multiple) for e in extent)
        else:
            # Stretch the images to fill the canvas: a fixed canvas means a fixed
            # matching time (and one network input shape) for any camera motion.
            # Depth precision comes from the resolution along x, so a wide canvas
            # buys precision; the stretch is limited to what matchers tolerate.
            self.width, self.height = canvas
            self.focal *= (np.array(canvas) - 2) / canvas_of(self.focal)[2]
            self.focal = np.minimum(self.focal, max_stretch * self.focal.min())
            (h1, h2), low, _ = canvas_of(self.focal)
        self.cx, self.cy = -low
        shift = np.array([[1, 0, self.cx], [0, 1, self.cy], [0, 0, 1.0]])
        self.h1, self.h2 = shift @ h1, shift @ h2

    def warp(self, first, second):
        size = (self.width, self.height)
        return (cv2.warpPerspective(first, self.h1, size, flags=cv2.INTER_LINEAR),
                cv2.warpPerspective(second, self.h2, size, flags=cv2.INTER_LINEAR))

    def depth(self, disparity, valid=None):
        """Depth along the first optical axis on the first image grid (nan = invalid),
        from a disparity map of the rectified first image."""
        disparity = disparity.astype(np.float32)
        ok = np.isfinite(disparity) & (disparity > 0.5)
        if valid is not None:
            ok &= valid
        full = np.full(self.size[::-1], 255, np.uint8)
        in_first, in_second = (m == 255 for m in self.warp(full, full))
        cols = np.arange(self.width, dtype=np.float32)[None] - np.nan_to_num(disparity)
        rows = np.repeat(np.arange(self.height, dtype=np.float32)[:, None], self.width, 1)
        ok &= in_first & (cv2.remap(in_second.astype(np.float32), cols, rows, cv2.INTER_LINEAR) > 0.99)
        # Do not interpolate across depth edges.
        d = np.where(ok, disparity, 0)
        kernel = np.ones((3, 3), np.uint8)
        ok &= cv2.dilate(d, kernel) - cv2.erode(d, kernel) < 1.0 + 0.02 * d
        back = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP  # sample at h1 @ (u, v, 1)
        d = cv2.warpPerspective(d, self.h1, self.size, flags=back)
        ok = cv2.warpPerspective(ok.astype(np.float32), self.h1, self.size, flags=back) > 0.99
        # Depth along the rectified axis is focal * baseline / d; dividing by that
        # axis' share of the first view's ray (u, v, 1) gives depth along the first axis.
        u, v = np.arange(self.size[0], dtype=np.float32), np.arange(self.size[1], dtype=np.float32)
        a = self.axis.astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = np.float32(self.focal[0] * self.baseline) / (d * (a[0] * u + a[1] * v[:, None] + a[2]))
        return np.where(ok & (depth > 0), depth, np.nan)


def sgbm_disparity(left, right, *, num_disparities=256, block_size=5):
    """Semi-global block matching on rectified BGR images: disparity and validity."""
    channels = left.shape[2] if left.ndim == 3 else 1
    matcher = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=num_disparities, blockSize=block_size,
        P1=8 * channels * block_size**2, P2=64 * channels * block_size**2,
        uniquenessRatio=5, disp12MaxDiff=1, speckleWindowSize=100, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_HH,
    )
    disparity = matcher.compute(left, right).astype(np.float32) / 16.0
    return disparity, disparity > 0


def _grow_static(static):
    """Fill gaps in the mask of what is rigid with the camera, where matching
    failed on it, and add a margin for its blurry outline."""
    static = cv2.morphologyEx(static.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    return cv2.dilate(static, np.ones((5, 5), np.uint8)).astype(bool)


@dataclass
class Result:
    points: np.ndarray    # Nx3 float32 in the first camera frame
    colors: np.ndarray    # Nx3 uint8 BGR from the first image
    rotation: np.ndarray  # corrected pose, x2 = rotation @ x1 + translation
    translation: np.ndarray
    method: str           # method that produced the points (may be a fallback)
    epipolar_px: float    # median epipolar residual of the matches, nan without matches
    depth: np.ndarray     # HxW depth of the first view, nan where unknown


def reconstruct(
    first, second, k, rotation, translation, *, method="flow", learned=None,
    refine_pose_from_images=True, max_depth=30.0, min_parallax_deg=0.5,
    consistency_px=1.0, epipolar_px=1.0, static_px=1.5,
    num_disparities=256, block_size=5, stereo_size=(960, 608), blackout=True,
):
    """Reconstruct the first view of two undistorted BGR images of one camera.

    `rotation`, `translation`: measured pose with x2 = rotation @ x1 + translation.
    `learned`: a `xyz_stereo.learned.Models`, required for `s2m2` and `raft`.
    `stereo_size`: (width, height) of the rectified images `s2m2` matches.
    Pixels that stay put in the image although the camera moved (`static_px`)
    belong to something mounted on the camera, e.g. a gripper, and are dropped.
    `blackout`: also paint them black in the images `s2m2` and `sgbm` match.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if method in LEARNED and learned is None:
        raise ValueError(f"method '{method}' needs the learned models")
    if first.shape != second.shape or first.ndim != 3 or first.dtype != np.uint8:
        raise ValueError("Both input images must be bgr8 and have the same size")
    r = np.asarray(rotation, dtype=np.float64)
    t = np.asarray(translation, dtype=np.float64).reshape(3)
    if not np.isfinite(t).all() or np.linalg.norm(t) < 1e-9:
        raise ValueError("Stereo requires a finite, nonzero baseline")
    if not np.isfinite(max_depth) or max_depth <= 0:
        raise ValueError("max_depth must be finite and positive")
    k = np.asarray(k, dtype=np.float64)
    size = (first.shape[1], first.shape[0])
    if method not in LEARNED:
        gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (first, second)]

    def match(homography=None, quick=False):
        if method in LEARNED:
            # For the pose alone a shorter, unchecked flow does: the fit is robust.
            options = {"iterations": 8, "check": False} if quick else {}
            flow, error = learned.flow(first, second, **options)
        else:
            flow, error = dis_flow(*gray, homography)
        moving = cv2.magnitude(flow[..., 0], flow[..., 1]) > static_px
        static[(error < consistency_px) & ~moving] = True
        return flow, (error < consistency_px) & moving

    def pose_from(flow, good):
        """Corrected pose if the matches support one, and their median residual."""
        v, u = np.nonzero(good)
        if len(u) < 500:
            return r, t, np.nan
        pick = np.random.default_rng(0).choice(len(u), min(POSE_MATCHES, len(u)), replace=False)
        x1 = np.c_[u[pick], v[pick]].astype(np.float64)
        x2 = x1 + flow[v[pick], u[pick]]
        before = np.median(np.abs(epipolar_residual(k, r, t, x1, x2)))
        if not refine_pose_from_images:
            return r, t, before
        r_new, t_new = refine_pose(k, r, t, x1, x2)
        after = np.median(np.abs(epipolar_residual(k, r_new, t_new, x1, x2)))
        return (r_new, t_new, after) if after < before else (r, t, before)

    def flow_depth(flow, good, r, t):
        depth, residual, parallax = triangulate(k, r, t, flow)
        keep = good & (np.abs(residual) < epipolar_px) & (parallax > min_parallax_deg)
        return np.where(keep, depth, np.nan)

    static = np.zeros(size[::-1], dtype=bool)  # seen at rest by any matching pass
    hidden = None
    stereo = method in ("s2m2", "sgbm")  # the flow only serves the pose
    flow, good = match(quick=stereo)
    if method not in LEARNED and good.mean() < 0.2:
        # Image motion too large for DIS: pre-warp for a wall facing the camera at
        # the distance that gives the most matches.
        k_inv = np.linalg.inv(k)
        for distance in BOOTSTRAP_DISTANCES:
            guess = match(k @ (r + np.outer(t, [0, 0, 1.0]) / distance) @ k_inv)
            if guess[1].sum() > good.sum():
                flow, good = guess
    r_fit, t_fit, residual = pose_from(flow, good)
    used = method
    if stereo:
        try:
            rectification = Rectification(
                k, r_fit, t_fit, size, canvas=stereo_size if method == "s2m2" else None)
        except ValueError:
            used = "raft" if method == "s2m2" else "flow"
            if method == "s2m2":  # triangulate a checked flow instead
                flow, good = match()
                r_fit, t_fit, residual = pose_from(flow, good)
            depth = flow_depth(flow, good, r_fit, t_fit)
        else:
            # What is mounted on the camera contradicts the scene's geometry and
            # misleads the matcher, so it is blacked out in both views. A large
            # black area can mislead it as well, see the README.
            hidden = _grow_static(static)
            painted = hidden & blackout
            left, right = rectification.warp(*(np.where(painted[..., None], np.uint8(0), image)
                                               for image in (first, second)))
            if method == "s2m2":
                disparity, valid = learned.disparity(left, right)
            else:
                disparity, valid = sgbm_disparity(
                    left, right, num_disparities=num_disparities, block_size=block_size)
            depth = rectification.depth(disparity, valid)
    else:
        depth = flow_depth(flow, good, r_fit, t_fit)
    if method == "flow":
        # Second pass: pre-warp with the dominant plane, so DIS only sees the parallax.
        rays = _rays(k, size)
        points = (rays * depth[..., None])[np.isfinite(depth) & (depth <= max_depth)]
        plane = _fit_plane(points, np.random.default_rng(0))
        if plane is not None:
            normal, distance = plane
            homography = k @ (r_fit + np.outer(t_fit, normal) / distance) @ np.linalg.inv(k)
            flow2, good2 = match(homography)
            r2, t2, residual2 = pose_from(flow2, good2)
            depth2 = flow_depth(flow2, good2, r2, t2)
            if np.isfinite(depth2).sum() > np.isfinite(depth).sum():
                depth, r_fit, t_fit, residual = depth2, r2, t2, residual2
    static = _grow_static(static) if hidden is None else hidden
    depth = np.where(static | ~(depth <= max_depth), np.nan, depth)
    valid = np.isfinite(depth)
    v, u = np.nonzero(valid)
    points = (np.c_[u, v, np.ones(len(u))] @ np.linalg.inv(k).T * depth[v, u][:, None]).astype("<f4")
    return Result(points, first[valid], r_fit, t_fit, used, float(residual), depth)
