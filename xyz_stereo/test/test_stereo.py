import cv2
import numpy as np
import pytest

from xyz_stereo.stereo import MotionStereoReconstructor, StereoReconstructor, rotation_from_xyzw


SIZE = (320, 240)
K = np.array([[270.0, 0, 160], [0, 270.0, 120], [0, 0, 1]])
D = np.zeros(5)


@pytest.mark.parametrize(("translation", "rvec", "vertical", "flip"), [
    ((-0.12, 0, 0), (0, 0, 0), False, False),
    ((0.12, 0, 0), (0, 0, 0), False, True),
    ((0, -0.12, 0), (0, 0, 0), True, False),
    ((0, 0.12, 0), (0, 0, 0), True, True),
    ((-0.12, 0.028, -0.04), (0.015, -0.04, 0.025), False, False),
    ((-0.02, 0.12, 0.04), (0.03, 0.015, -0.02), True, True),
])
def test_recovers_plane_in_original_left_frame(translation, rvec, vertical, flip):
    t = np.array(translation)
    r = cv2.Rodrigues(np.array(rvec, dtype=float))[0]
    reconstructor = StereoReconstructor(
        SIZE, K, D, K, D, r, t, num_disparities=64, alpha=0.5,
    )
    assert (reconstructor.vertical, reconstructor.flip) == (vertical, flip)
    rng = np.random.default_rng(42)
    left = rng.integers(0, 256, size=SIZE[::-1], dtype=np.uint8)
    left = cv2.GaussianBlur(left, (3, 3), 0.65)

    # Render a textured plane at constant Z in the *unrectified* left frame.
    # Its image in the right camera follows the plane-induced homography.
    distance = 2.0
    homography = K @ (r + np.outer(t, [0, 0, 1]) / distance) @ np.linalg.inv(K)
    right = cv2.warpPerspective(left, homography, SIZE)
    points = reconstructor.reconstruct(left, right)

    assert points.dtype == np.dtype("<f4")
    assert len(points) > 10_000
    assert np.quantile(np.abs(points[:, 2] - distance), 0.9) < 0.06
    assert np.ptp(points[:, 0]) > 0.5
    assert np.ptp(points[:, 1]) > 0.5


@pytest.mark.parametrize("camera_motion", [
    (0.0, -0.025, 0.055),  # mostly forward: epipole inside the image
    (0.03, 0.0, 0.0),
])
def test_motion_stereo_recovers_tilted_plane(camera_motion):
    t = -np.array(camera_motion)
    normal = np.array([0.0, -0.5, 0.866])
    distance = 0.2
    rng = np.random.default_rng(7)
    noise = rng.integers(0, 256, size=SIZE[::-1], dtype=np.uint8)
    first = cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 2.0), None, 0, 255, cv2.NORM_MINMAX)
    homography = K @ (np.eye(3) + np.outer(t, normal) / distance) @ np.linalg.inv(K)
    second = cv2.warpPerspective(first, homography, SIZE)
    points = MotionStereoReconstructor(SIZE, K, t).reconstruct(first, second)

    assert points.dtype == np.dtype("<f4")
    assert len(points) > 10_000
    assert np.quantile(np.abs(points @ normal - distance), 0.9) < 0.005


def test_colors_come_from_first_image_pixels():
    t = np.array([-0.03, 0.0, 0.0])
    rng = np.random.default_rng(8)
    noise = rng.integers(0, 256, size=SIZE[::-1], dtype=np.uint8)
    first = cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 2.0), None, 0, 255, cv2.NORM_MINMAX)
    homography = K @ (np.eye(3) + np.outer(t, [0, 0, 1]) / 0.2) @ np.linalg.inv(K)
    second = cv2.warpPerspective(first, homography, SIZE)
    colors = np.dstack([first, 255 - first, np.zeros_like(first)])

    points, point_colors = MotionStereoReconstructor(SIZE, K, t).reconstruct(first, second, colors)
    assert point_colors.shape == (len(points), 3)
    pixels = points @ K.T
    u, v = np.round(pixels[:, :2] / pixels[:, 2:]).astype(int).T
    # float32 points: reprojection can round to a neighbouring pixel.
    assert (point_colors == colors[v, u]).all(axis=1).mean() > 0.99

    sgbm = StereoReconstructor(SIZE, K, D, K, D, np.eye(3), t, num_disparities=64, alpha=0.5)
    points, point_colors = sgbm.reconstruct(first, second, colors)
    assert len(points) > 10_000 and point_colors.shape == (len(points), 3)


def test_zero_baseline_is_rejected():
    with pytest.raises(ValueError, match="nonzero baseline"):
        StereoReconstructor(SIZE, K, D, K, D, np.eye(3), np.zeros(3))


def test_quaternion_xyzw_matches_target_from_source_rotation():
    q = [0, 0, np.sqrt(0.5), np.sqrt(0.5)]
    np.testing.assert_allclose(rotation_from_xyzw(q) @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_depth_limit_filters_far_plane():
    reconstructor = StereoReconstructor(
        SIZE, K, D, K, D, np.eye(3), np.array([-0.12, 0, 0]),
        num_disparities=32, max_depth=1.5,
    )
    rng = np.random.default_rng(43)
    left = rng.integers(0, 256, size=SIZE[::-1], dtype=np.uint8)
    right = cv2.warpAffine(left, np.float32([[1, 0, -16], [0, 1, 0]]), SIZE)
    assert reconstructor.reconstruct(left, right).shape == (0, 3)
