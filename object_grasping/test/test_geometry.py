import numpy as np
import pytest

from object_grasping.geometry import (
    compute_grasp_targets, depth_to_meters, mask_to_points, quaternion_to_matrix,
    transform_points)


K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])


def test_mask_to_points_uses_crop_offset_and_drops_invalid_depth():
    depth = np.full((480, 640), 1.0, dtype=np.float32)
    depth[250, 330] = 0.0
    mask = np.zeros((20, 20), dtype=bool)
    mask[10, 10] = True  # full image pixel (330, 250): invalid depth
    mask[0, 0] = True  # full image pixel (320, 240): principal point
    points = mask_to_points(mask, depth, K, crop_offset=(320, 240))
    np.testing.assert_allclose(points, [[0.0, 0.0, 1.0]])


def test_mask_to_points_back_projects_plane():
    depth = np.full((480, 640), 2.0, dtype=np.float32)
    mask = np.zeros((480, 640), dtype=bool)
    mask[240, 420] = True
    points = mask_to_points(mask, depth, K)
    np.testing.assert_allclose(points, [[100 * 2.0 / 500, 0.0, 2.0]])


def test_depth_to_meters_converts_millimeters():
    np.testing.assert_allclose(depth_to_meters(np.array([[1500]], dtype=np.uint16)), [[1.5]])


def test_transform_points_rotates_and_translates():
    # 90 deg about z
    rotation = quaternion_to_matrix(0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4))
    out = transform_points(np.array([[1.0, 0.0, 0.0]]), rotation, [0.0, 0.0, 1.0])
    np.testing.assert_allclose(out, [[0.0, 1.0, 1.0]], atol=1e-12)


def test_grasp_targets_mean_xy_and_top_percentile_z():
    rng = np.random.default_rng(0)
    xy = rng.uniform(-0.02, 0.02, size=(10000, 2)) + [0.5, -0.1]
    z = rng.uniform(0.70, 0.80, size=(10000, 1))
    targets = compute_grasp_targets(np.hstack((xy, z)))
    np.testing.assert_allclose(targets.preliminary[:2], [0.5, -0.1], atol=1e-3)
    assert targets.preliminary[2] == pytest.approx(0.795, abs=2e-3)
    np.testing.assert_allclose(targets.pre_grasp - targets.preliminary, [0, 0, 0.10])
    assert targets.num_points == 10000


def test_grasp_targets_without_points_raises():
    with pytest.raises(ValueError):
        compute_grasp_targets(np.zeros((0, 3)))
