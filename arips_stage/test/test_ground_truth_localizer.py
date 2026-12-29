import math

import pytest

from arips_stage.ground_truth_localizer import (
    add_pose_error,
    quat_conjugate,
    quat_multiply,
    quat_rotate,
    transform_compose,
    transform_inverse,
)

IDENTITY_ROT = (0.0, 0.0, 0.0, 1.0)


def yaw_quat(yaw):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def assert_quat_close(q1, q2):
    # quaternions are equivalent up to sign
    if sum(a * b for a, b in zip(q1, q2)) < 0:
        q2 = tuple(-c for c in q2)
    assert q1 == pytest.approx(q2, abs=1e-9)


def test_quat_rotate_identity():
    assert quat_rotate(IDENTITY_ROT, (1.0, 2.0, 3.0)) == pytest.approx((1.0, 2.0, 3.0))


def test_quat_rotate_quarter_turn():
    rotated = quat_rotate(yaw_quat(math.pi / 2), (1.0, 0.0, 0.0))
    assert rotated == pytest.approx((0.0, 1.0, 0.0), abs=1e-9)


def test_transform_compose_translations():
    t1 = ((1.0, 2.0, 0.0), IDENTITY_ROT)
    t2 = ((3.0, 4.0, 0.0), IDENTITY_ROT)
    translation, rotation = transform_compose(t1, t2)
    assert translation == pytest.approx((4.0, 6.0, 0.0))
    assert_quat_close(rotation, IDENTITY_ROT)


def test_transform_compose_rotations():
    t1 = ((0.0, 0.0, 0.0), yaw_quat(math.pi / 2))
    t2 = ((1.0, 0.0, 0.0), IDENTITY_ROT)
    # t2 first (1 m in x), then rotate 90 degrees: y = 1
    translation, rotation = transform_compose(t1, t2)
    assert translation == pytest.approx((0.0, 1.0, 0.0), abs=1e-9)
    assert_quat_close(rotation, yaw_quat(math.pi / 2))


def test_transform_inverse_round_trip():
    transform = ((1.0, 2.0, 3.0), yaw_quat(0.7))
    translation, rotation = transform_compose(transform, transform_inverse(transform))
    assert translation == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)
    assert_quat_close(rotation, IDENTITY_ROT)


def test_map_from_odom_corrects_drift():
    """map -> odom composed with drifted odom -> base must give the true pose."""
    map_from_base = ((5.0, -2.0, 0.0), yaw_quat(1.2))  # ground truth
    odom_from_base = ((4.6, -1.8, 0.0), yaw_quat(1.15))  # drifted odometry
    map_from_odom = transform_compose(map_from_base, transform_inverse(odom_from_base))
    translation, rotation = transform_compose(map_from_odom, odom_from_base)
    assert translation == pytest.approx(map_from_base[0], abs=1e-9)
    assert_quat_close(rotation, map_from_base[1])


def test_quat_multiply_with_conjugate():
    quat = (0.1, 0.2, 0.3, 0.4)
    norm = math.sqrt(sum(c * c for c in quat))
    quat = tuple(c / norm for c in quat)
    assert_quat_close(quat_multiply(quat, quat_conjugate(quat)), IDENTITY_ROT)


def test_pose_error_shifts_and_turns_in_place():
    translation, rotation = add_pose_error(((5.0, -2.0, 0.0), yaw_quat(1.2)), (0.03, -0.02, 0.1))
    assert translation == pytest.approx((5.03, -2.02, 0.0))
    assert_quat_close(rotation, yaw_quat(1.3))
