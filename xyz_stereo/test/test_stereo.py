import cv2
import numpy as np
import pytest

from xyz_stereo.stereo import (
    Rectification, epipolar_residual, reconstruct, refine_pose, rotation_from_xyzw,
)


SIZE = (320, 240)
K = np.array([[270.0, 0, 160], [0, 270.0, 120], [0, 0, 1]])
NORMAL = np.array([0.0, -0.5, 0.866])  # tilted plane NORMAL @ p = DISTANCE in the first view
DISTANCE = 0.2


def scene(r, t, seed=7):
    """BGR views of a textured tilted plane; the second follows the plane homography."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, size=(SIZE[1], SIZE[0], 3), dtype=np.uint8)
    first = cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 2.0), None, 0, 255, cv2.NORM_MINMAX)
    homography = K @ (r + np.outer(t, NORMAL) / DISTANCE) @ np.linalg.inv(K)
    return first, cv2.warpPerspective(first, homography, SIZE)


def rotation(*rvec):
    return cv2.Rodrigues(np.array(rvec, dtype=float))[0]


@pytest.mark.parametrize("method", ["flow", "sgbm"])
@pytest.mark.parametrize(("camera_motion", "rvec"), [
    ((0.03, 0.0, 0.0), (0, 0, 0)),
    ((-0.03, 0.0, 0.0), (0, 0, 0)),           # first view is the right one
    ((0.0, 0.03, 0.0), (0, 0, 0)),            # vertical baseline
    ((0.03, 0.01, 0.012), (0.01, -0.02, 0.015)),
])
def test_recovers_tilted_plane(method, camera_motion, rvec):
    r = rotation(*rvec)
    t = -r @ np.array(camera_motion)
    first, second = scene(r, t)
    result = reconstruct(first, second, K, r, t, method=method, num_disparities=128)

    assert result.method == method
    assert result.points.dtype == np.dtype("<f4")
    assert len(result.points) > 10_000
    assert np.quantile(np.abs(result.points @ NORMAL - DISTANCE), 0.9) < 0.004


@pytest.mark.parametrize("method", ["flow", "sgbm"])
def test_forward_motion_is_triangulated_from_flow(method):
    # Mostly along the viewing direction: the epipole is inside the image.
    t = -np.array([0.0, -0.025, 0.055])
    first, second = scene(np.eye(3), t)
    result = reconstruct(first, second, K, np.eye(3), t, method=method)

    assert result.method == "flow"
    assert len(result.points) > 10_000
    assert np.quantile(np.abs(result.points @ NORMAL - DISTANCE), 0.9) < 0.005


def test_wrong_measured_rotation_is_corrected():
    r = rotation(0.01, -0.02, 0.015)
    t = -r @ np.array([0.03, 0.0, 0.0])
    first, second = scene(r, t)
    measured = rotation(0.006, 0.0, -0.012) @ r  # about 0.8 deg off, none about the pan axis y

    fixed = reconstruct(first, second, K, measured, t, method="flow")
    kept = reconstruct(first, second, K, measured, t, method="flow", refine_pose_from_images=False)

    assert fixed.epipolar_px < 0.3 < kept.epipolar_px
    np.testing.assert_allclose(np.linalg.norm(fixed.translation), np.linalg.norm(t))
    assert np.quantile(np.abs(fixed.points @ NORMAL - DISTANCE), 0.9) < 0.006
    assert len(fixed.points) > 1.3 * len(kept.points)


def test_refine_pose_keeps_unobservable_parts_and_baseline_length():
    rng = np.random.default_rng(3)
    points = np.c_[rng.uniform(-0.1, 0.1, (500, 2)), rng.uniform(0.15, 0.4, 500)]
    r, t = rotation(0.01, 0.02, -0.01), np.array([-0.03, 0.004, 0.006])
    x1 = points @ K.T
    x2 = (points @ r.T + t) @ K.T
    x1, x2 = x1[:, :2] / x1[:, 2:], x2[:, :2] / x2[:, 2:]

    r_fit, t_fit = refine_pose(K, rotation(0.006, 0.0, 0.008) @ r, t, x1, x2)

    assert np.median(np.abs(epipolar_residual(K, r_fit, t_fit, x1, x2))) < 0.02
    np.testing.assert_allclose(np.linalg.norm(t_fit), np.linalg.norm(t))
    assert np.degrees(np.linalg.norm(cv2.Rodrigues(r_fit @ r.T)[0])) < 0.2


def test_refine_pose_keeps_the_measured_pan():
    # Matches barely observe a rotation about the image axis perpendicular to the
    # baseline, but it sets the depth scale: it must not follow image noise.
    rng = np.random.default_rng(5)
    points = np.c_[rng.uniform(-0.1, 0.1, (500, 2)), rng.uniform(0.15, 0.4, 500)]
    r, t = np.eye(3), np.array([-0.05, 0.0, 0.0])
    x1 = points @ K.T
    x2 = (points @ r.T + t) @ K.T
    x1, x2 = x1[:, :2] / x1[:, 2:], x2[:, :2] / x2[:, 2:]
    x2 += rng.normal(0, 0.3, x2.shape)

    r_fit, _ = refine_pose(K, rotation(0.0, 0.003, 0.0), t, x1, x2)

    pan = cv2.Rodrigues(r_fit)[0].ravel()[1]
    assert abs(pan - 0.003) < 0.0003


def test_rectification_puts_matches_on_one_row():
    r, t = rotation(0.02, -0.03, 0.04), np.array([-0.03, 0.01, 0.012])
    rectification = Rectification(K, r, t, SIZE)
    rng = np.random.default_rng(4)
    points = np.c_[rng.uniform(-0.05, 0.05, (200, 2)), rng.uniform(0.15, 0.4, 200)]

    def rectified(h, p):
        x = p @ K.T @ h.T
        return x[:, :2] / x[:, 2:]

    left, right = rectified(rectification.h1, points), rectified(rectification.h2, points @ r.T + t)
    np.testing.assert_allclose(left[:, 1], right[:, 1], atol=1e-6)
    disparity = left[:, 0] - right[:, 0]
    assert (disparity > 0).all()
    depth = points @ rectification.r1[2]  # along the rectified optical axis
    np.testing.assert_allclose(disparity, rectification.focal[0] * rectification.baseline / depth)


def test_rectification_fills_a_fixed_canvas_and_recovers_depth():
    r, t = rotation(0.02, -0.03, 0.04), np.array([-0.03, 0.01, 0.012])
    rectification = Rectification(K, r, t, SIZE, canvas=(480, 256))
    first, second = scene(r, t)

    left, right = rectification.warp(first, second)

    assert left.shape == right.shape == (256, 480, 3)
    assert rectification.focal[0] > 1.2 * rectification.focal[1]  # stretched along x
    filled = np.nonzero(left.any(axis=2))
    assert np.ptp(filled[1]) > 470 and np.ptp(filled[0]) > 250
    # Disparity of the scene's plane, from its homography between the rectified views.
    k_inv = np.linalg.inv(K)
    plane = K @ (r + np.outer(t, NORMAL) / DISTANCE) @ k_inv
    to_right = rectification.h2 @ plane @ np.linalg.inv(rectification.h1)
    u, v = np.meshgrid(np.arange(480.0), np.arange(256.0))
    x = np.stack([u, v, np.ones_like(u)], axis=-1) @ to_right.T
    depth = rectification.depth(u - x[..., 0] / x[..., 2])
    pixels = np.dstack([*np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1])), np.ones(SIZE[::-1])])
    points = (pixels @ k_inv.T * depth[..., None])[np.isfinite(depth)]
    assert len(points) > 0.5 * depth.size
    np.testing.assert_allclose(points @ NORMAL, DISTANCE, atol=2e-4)


def test_forward_motion_cannot_be_rectified():
    with pytest.raises(ValueError, match="viewing direction"):
        Rectification(K, np.eye(3), np.array([0.0, 0.01, -0.05]), SIZE)


def test_colors_come_from_first_image_pixels():
    t = np.array([-0.03, 0.0, 0.0])
    first, second = scene(np.eye(3), t, seed=8)
    for method in ("flow", "sgbm"):
        result = reconstruct(first, second, K, np.eye(3), t, method=method, num_disparities=128)
        assert result.colors.shape == (len(result.points), 3)
        pixels = result.points @ K.T
        u, v = np.round(pixels[:, :2] / pixels[:, 2:]).astype(int).T
        # float32 points: reprojection can round to a neighbouring pixel.
        assert (result.colors == first[v, u]).all(axis=1).mean() > 0.99


@pytest.mark.parametrize(("method", "blackout"), [
    ("flow", True), ("sgbm", True), ("sgbm", False)])
def test_parts_fixed_to_the_camera_are_dropped(method, blackout):
    t = np.array([-0.03, 0.0, 0.0])
    first, second = scene(np.eye(3), t)
    # A textured "gripper" that does not move in the image.
    gripper = np.random.default_rng(5).integers(0, 256, size=(80, 100, 3), dtype=np.uint8)
    gripper = cv2.GaussianBlur(gripper, (0, 0), 1.5)
    first[80:160, 20:120] = second[80:160, 20:120] = gripper
    result = reconstruct(first, second, K, np.eye(3), t, method=method, blackout=blackout,
                         num_disparities=128)
    assert len(result.points) > 10_000
    assert not np.isfinite(result.depth[90:150, 30:110]).any()


def test_depth_limit_filters_far_plane():
    t = np.array([-0.03, 0.0, 0.0])
    first, second = scene(np.eye(3), t)
    assert len(reconstruct(first, second, K, np.eye(3), t, max_depth=0.1).points) == 0


def test_invalid_inputs_are_rejected():
    first, second = scene(np.eye(3), np.array([-0.03, 0.0, 0.0]))
    with pytest.raises(ValueError, match="nonzero baseline"):
        reconstruct(first, second, K, np.eye(3), np.zeros(3))
    with pytest.raises(ValueError, match="method must be"):
        reconstruct(first, second, K, np.eye(3), np.array([-0.03, 0, 0]), method="magic")
    with pytest.raises(ValueError, match="needs the learned models"):
        reconstruct(first, second, K, np.eye(3), np.array([-0.03, 0, 0]), method="s2m2")


def test_quaternion_xyzw_matches_target_from_source_rotation():
    q = [0, 0, np.sqrt(0.5), np.sqrt(0.5)]
    np.testing.assert_allclose(rotation_from_xyzw(q) @ [1, 0, 0], [0, 1, 0], atol=1e-12)
