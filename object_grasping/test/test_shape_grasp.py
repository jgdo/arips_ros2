import math
from types import SimpleNamespace

import numpy as np
import pytest

from object_grasping.geometry import compute_shape_pick_pose
from object_grasping.pipeline import GraspPipeline, WristView
from object_grasping.shape_grasp import (
    Polygon, ShapeImage, build_shape_image, close_shape_gaps, detect_shape_grasp,
    extract_contours, generate_candidates, joint_movement_cost, threshold_mask)


def _grid(xs, ys, z=0.20):
    xx, yy = np.meshgrid(xs, ys)
    return np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, z)))


def _slab(width=0.08, height=0.03, z=0.20):
    # 0.25 mm spacing: denser than one point per shape pixel, like the stereo cloud.
    return _grid(np.arange(-width / 2, width / 2 + 1e-9, 0.00025),
                 np.arange(-height / 2, height / 2 + 1e-9, 0.00025), z)


def test_shape_image_has_absolute_heights_and_highest_point_wins():
    low = _slab()
    low[:, 2] = 0.20 + (low[:, 0] + 0.04)  # 0 to 8 cm below the top along x
    farther_duplicates = low.copy()
    farther_duplicates[:, 2] += 0.10  # farther from the virtual camera: must lose
    shape = build_shape_image(np.vstack((low, farther_duplicates)))
    assert shape.image.shape == (128, 128)
    row = shape.image[64]

    def value_at(depth):  # on the ramp, x is the depth below the top
        return int(row[int((-0.04 + depth - shape.origin_tool[0]) / shape.metres_per_pixel)])
    # The top is taken where 2% of the pixels (less than 1 mm of the ramp) are higher.
    assert value_at(0.0003) == 255
    assert value_at(0.015) == pytest.approx(128, abs=8)
    assert value_at(0.029) == pytest.approx(8, abs=8)
    # Lower points are left out, they would only widen the image.
    assert shape.metres_per_pixel * 128 < 0.045


def test_stray_points_far_below_do_not_shrink_the_object():
    cube = _slab(width=0.04, height=0.04)
    stray = _grid(np.arange(0.2, 0.21, 0.001), np.arange(0.2, 0.21, 0.001), z=0.95)
    alone, mixed = build_shape_image(cube), build_shape_image(np.vstack((cube, stray)))
    assert mixed.metres_per_pixel == alone.metres_per_pixel
    assert (mixed.image == alone.image).all()


def test_almost_flat_top_is_used_completely():
    # A cube top that stereo sees 2 mm lower at one side, with a few stray points above
    points = _slab(width=0.04, height=0.04)
    points[:, 2] += 0.05 * (points[:, 0] + 0.02)
    points[:20, 2] -= 0.02
    result = detect_shape_grasp(points)
    assert (result.contour_mask == result.shape.mask).mean() > 0.999
    assert result.selected.opening == pytest.approx(0.04, abs=0.002)


def test_shape_image_flat_object_is_white_silhouette():
    shape = build_shape_image(_slab())
    assert set(np.unique(shape.image[shape.mask])) == {255}
    assert not shape.mask[0, 0]


def test_ring_has_outer_and_inner_contour_and_grasps_the_ring():
    angles = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
    radii = np.arange(0.02, 0.04 + 1e-9, 0.00025)
    aa, rr = np.meshgrid(angles, radii)
    points = np.column_stack(((rr * np.cos(aa)).ravel(), (rr * np.sin(aa)).ravel(),
                              np.full(aa.size, 0.20)))
    result = detect_shape_grasp(points)
    outer = [p for p in result.polygons if p.is_outer]
    inner = [p for p in result.polygons if not p.is_outer]
    assert len(outer) == 1 and len(inner) >= 1
    assert result.selected is not None
    # From an outer segment the ray first hits the hole contour: opening is the
    # radial thickness of the ring (20 mm), not its diameter.
    assert result.selected.opening == pytest.approx(0.02, abs=0.006)
    centre = np.array(result.selected.center_tool)
    assert 0.02 < np.linalg.norm(centre) < 0.045  # centre lies on the ring material


def _sparse_slab(width=0.03, height=0.02, spacing=0.0006, z=0.20):
    # ~0.6 mm spacing on a 30 mm object: points land only every ~2 shape
    # pixels (metres_per_pixel ~0.28 mm), like the sparse cloud of a small
    # object in the screenshot.
    return _grid(np.arange(-width / 2, width / 2 + 1e-9, spacing),
                 np.arange(-height / 2, height / 2 + 1e-9, spacing), z)


def test_sparse_small_object_is_closed_into_one_solid_silhouette():
    result = detect_shape_grasp(_sparse_slab())
    assert result.close_iterations == 2
    outer = [p for p in result.polygons if p.is_outer]
    inner = [p for p in result.polygons if not p.is_outer]
    assert len(outer) == 1 and inner == []
    assert result.selected is not None
    # The inward ray crosses the whole 20 mm short dimension, not a hole edge.
    assert result.selected.opening == pytest.approx(0.02, abs=0.003)
    assert np.linalg.norm(np.array(result.selected.center_tool)) < 0.005


def test_sparse_small_object_fragments_without_closing():
    # Points four shape pixels apart: more than the gaps the shape image fills
    # itself. Without closing, each isolated pixel is below the minimum
    # contour area, so the perforated mask yields no usable outer contour at all.
    with pytest.raises(ValueError, match='no outer contour'):
        detect_shape_grasp(_sparse_slab(spacing=0.0012), close_iterations=0)


def test_shape_image_has_no_empty_lines_between_points():
    points = _sparse_slab(spacing=0.00045)  # 1.6 shape pixels: every third line is empty
    points[:, 2] += 0.2 * points[:, 0]  # tilted, so filled pixels need sensible heights
    shape = build_shape_image(points)
    vs, us = np.nonzero(shape.mask)
    inside = (slice(vs.min(), vs.max() + 1), slice(us.min(), us.max() + 1))
    assert shape.mask[inside].all()
    # The outline keeps its size
    size = np.array([np.ptp(us) + 1, np.ptp(vs) + 1]) * shape.metres_per_pixel
    assert size == pytest.approx([0.03, 0.02], abs=0.0007)
    # Heights fall steadily along x (6 mm in all), a black or stray line would break that
    steps = np.diff(shape.image[inside].astype(int), axis=1)
    assert (np.abs(steps) <= 4).all()


def test_close_shape_gaps_preserves_large_hole():
    mask = np.zeros((64, 64), dtype=bool)
    mask[10:54, 10:54] = True
    mask[22:42, 22:42] = False  # 20 px hole, like the centre of a tape roll
    closed = close_shape_gaps(mask, iterations=2)
    assert not closed[32, 32]
    assert closed[10:54, 10:54].sum() > mask[10:54, 10:54].sum() - 1
    assert (close_shape_gaps(mask, iterations=0) == mask).all()


def test_wide_object_has_all_candidates_rejected():
    result = detect_shape_grasp(_slab(width=0.08, height=0.08))
    assert result.selected is None
    assert result.candidates == []
    assert result.rejected_long > 0


def test_narrow_bar_best_candidate_crosses_the_short_dimension():
    result = detect_shape_grasp(_slab())
    selected = result.selected
    assert selected is not None
    assert selected.opening == pytest.approx(0.03, abs=0.003)
    assert np.linalg.norm(np.array(selected.center_tool)) < 0.005
    assert selected.score_parts['angle'] == pytest.approx(0.0, abs=1.0)
    assert selected.score_parts['length'] == 0.0  # both sides are 80 mm long


@pytest.mark.parametrize('weight', [0.0, 0.5, 2.0])
def test_center_weight_scales_distance_in_millimetres(weight):
    points = _slab()
    points = points[(points[:, 0] < -0.02) | (points[:, 1] < 0.004)]
    result = detect_shape_grasp(points, center_weight=weight)
    distances = []
    for candidate in result.candidates:
        distance_mm = math.dist(candidate.center_tool, result.mass_center_tool) * 1000
        distances.append(distance_mm)
        parts = candidate.score_parts
        assert parts['center'] == pytest.approx(weight * distance_mm)
        expected_score = parts['angle'] + parts['length'] + weight * distance_mm
        assert candidate.score == pytest.approx(expected_score)
    assert max(distances) > 1.0  # a centred candidate alone cannot test the weight


def test_short_opposite_segment_is_penalised():
    mask = np.zeros((64, 128), dtype=bool)
    mask[10:41, 10:91] = True
    shape = ShapeImage(image=np.where(mask, 255, 0).astype(np.uint8), mask=mask,
                       origin_tool=(0.0, 0.0), metres_per_pixel=0.001, num_points=int(mask.sum()))
    # Trapezoid: long top segment, 10 mm bottom segment opposite its centre.
    polygon = Polygon(points=np.array(
        [[10, 10], [90, 10], [55, 40], [45, 40]], dtype=np.float64), is_outer=True)
    result = generate_candidates(shape, [polygon])
    from_top = [c for c in result.candidates
                if np.allclose(c.source_px, [[10, 10], [90, 10]])]
    assert from_top
    candidate = from_top[0]
    assert candidate.score_parts['shorter_mm'] == pytest.approx(10.0)
    assert candidate.score_parts['length'] == pytest.approx(20.0)


def test_contour_epsilon_controls_polygon_precision():
    shape = build_shape_image(_slab())
    coarse = extract_contours(shape.mask, epsilon_fraction=0.05)
    fine = extract_contours(shape.mask, epsilon_fraction=0.001)
    assert len(coarse) == 1 and len(coarse[0].points) == 4
    assert len(fine[0].points) >= len(coarse[0].points)


def test_shape_pick_pose_transforms_centre_and_yaw_to_base():
    points_tool = _slab()
    points_base = points_tool + np.array([0.3, 0.1, 0.65])  # base z = 0.85 everywhere
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    pick = compute_shape_pick_pose(
        points_base, points_tool, rotation, np.array([0.3, 0.1, 0.9]),
        center_tool=(0.0, 0.0), angle_tool=0.0, reference_yaw=0.0)
    np.testing.assert_allclose(pick.position, [0.3, 0.1, 0.85])
    # Tool +x maps to base +y (yaw +90 deg). closest_yaw picks the gripper
    # equivalent (yaw or yaw+pi) closer to the reference; here +90 deg wins
    # against a slightly negative reference.
    pick = compute_shape_pick_pose(
        points_base, points_tool, rotation, np.array([0.3, 0.1, 0.9]),
        center_tool=(0.0, 0.0), angle_tool=0.0, reference_yaw=0.1)
    assert pick.yaw == pytest.approx(math.pi / 2)
    assert pick.near_center


def test_pixel_threshold_ignores_low_pixels_for_contour():
    points = _slab()
    points[:, 2] = 0.20 + (points[:, 0] + 0.04)  # height ramp: left bright, right dark
    shape = build_shape_image(points)
    full = threshold_mask(shape, 0)
    high = threshold_mask(shape, 200)
    assert 0 < high.sum() < 0.5 * full.sum()
    result = detect_shape_grasp(points, threshold=200)
    assert result.threshold == 200
    widths = []
    for polygon in result.polygons:
        if polygon.is_outer:
            widths.append(polygon.points[:, 0].max() - polygon.points[:, 0].min())
    assert widths and max(widths) < 0.6 * shape.image.shape[1]
    with pytest.raises(ValueError, match='pixel threshold'):
        # Nothing is brighter than 255, so a threshold above it empties the shape.
        detect_shape_grasp(points, threshold=300)


def test_joint_movement_cost_sums_revolute_degrees():
    current = {'joint_slider': 0.5, 'joint_2': 0.0, 'joint_3': 0.0, 'joint_4': 0.0}
    target = {'joint_slider': 0.9, 'joint_2': math.radians(10.0),
              'joint_3': math.radians(-20.0), 'joint_4': math.radians(5.0)}
    cost, degrees = joint_movement_cost(current, target, weight=0.25)
    assert degrees == pytest.approx(35.0)  # prismatic slider (metres) excluded
    assert cost == pytest.approx(8.75)
    cost, _ = joint_movement_cost(current, target, weight=0.5)
    assert cost == pytest.approx(17.5)


def test_pipeline_shape_branch_publishes_pick_pose():
    params = {'grasp_model': 'shape_contours', 'shape_contour_epsilon': 0.02,
              'shape_pixel_threshold': 128, 'shape_joint_weight': 0.25,
              'shape_image_size': 128, 'shape_max_opening': 0.045,
              'pick_radius': 0.02, 'z_percentile': 95.0}
    published = []
    node = SimpleNamespace(
        p=lambda name: params[name],
        publish_pick=lambda position, yaw: published.append((position, yaw)))
    pipeline = GraspPipeline(node)
    pipeline.detection = SimpleNamespace(yaw=0.0)
    points_tool = _slab()
    pipeline.wrist = WristView(
        image=np.zeros((8, 8, 3), dtype=np.uint8), correspondence=SimpleNamespace(),
        cloud=np.zeros((0, 3)), camera_pose=(np.eye(3), np.zeros(3)), K=np.eye(3),
        tool_pose=(np.eye(3), np.array([0.3, 0.1, 0.9])),
        points_object_base=points_tool + np.array([0.3, 0.1, 0.65]),
        points_tool=points_tool)
    result = pipeline.detect_grasp()
    assert result.shape_result is not None and result.shape_result.selected is not None
    assert result.pick is not None and pipeline.pick_pose is result.pick
    np.testing.assert_allclose(result.pick.position, [0.3, 0.1, 0.85], atol=0.005)
    assert len(published) == 1


def test_pipeline_joint_scoring_republishes_updated_pose():
    params = {'grasp_model': 'shape_contours', 'shape_contour_epsilon': 0.02,
              'shape_pixel_threshold': 128, 'shape_joint_weight': 0.25,
              'shape_image_size': 128, 'shape_max_opening': 0.045,
              'pick_radius': 0.02, 'z_percentile': 95.0}
    published = []
    joints = {'joint_slider': 0.0, 'joint_2': 0.0, 'joint_3': 0.0, 'joint_4': 0.0}
    node = SimpleNamespace(
        p=lambda name: params[name],
        publish_pick=lambda position, yaw: published.append((position, yaw)),
        current_arm_joints=lambda: dict(joints),
        tool_pose=lambda position, yaw: (tuple(position), yaw),
        compute_ik_branches=lambda pose: {
            1: {'joint_slider': 0.0, 'joint_2': pose[1], 'joint_3': 0.0, 'joint_4': 0.0}})
    pipeline = GraspPipeline(node)
    pipeline.detection = SimpleNamespace(yaw=0.0)
    points_tool = _slab()
    pipeline.wrist = WristView(
        image=np.zeros((8, 8, 3), dtype=np.uint8), correspondence=SimpleNamespace(),
        cloud=np.zeros((0, 3)), camera_pose=(np.eye(3), np.zeros(3)), K=np.eye(3),
        tool_pose=(np.eye(3), np.array([0.3, 0.1, 0.9])),
        points_object_base=points_tool + np.array([0.3, 0.1, 0.65]),
        points_tool=points_tool)
    result = pipeline.detect_grasp()
    selected = result.shape_result.selected
    assert selected is not None and result.pick is not None
    # All surviving candidates open along tool y, so the IK joint_2 must turn
    # by the pick yaw (90 deg): 0.25 points/deg -> 22.5 joint points.
    assert selected.score_parts['joint_deg'] == pytest.approx(90.0, abs=1.0)
    assert selected.score_parts['joint'] == pytest.approx(22.5, abs=0.5)
    assert len(published) == 1
    # Tuning a parameter re-runs detection and publishes the updated 3D pose.
    pipeline.shape_joint_weight = 0.0
    result = pipeline.detect_grasp()
    assert result.shape_result.selected.score_parts['joint'] == pytest.approx(0.0)
    assert len(published) == 2


def test_empty_and_degenerate_clouds_raise():
    with pytest.raises(ValueError, match='no points'):
        build_shape_image(np.zeros((0, 3)))
    with pytest.raises(ValueError, match='no extent'):
        build_shape_image(np.array([[0.0, 0.0, 0.2]]))
