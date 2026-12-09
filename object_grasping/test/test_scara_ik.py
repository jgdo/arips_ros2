import math
from types import SimpleNamespace

import numpy as np
import pytest

from object_grasping.geometry import GraspTargets, quaternion_to_matrix
from object_grasping.pipeline import Detection, GraspPipeline
from object_grasping.ros_interface import RosError, tool_down_quaternion
from object_grasping.scara_ik import (
    ScaraKinematics,
    elbow_sign_of,
    select_common_branch,
    select_stereo_plan,
)

# Minimal URDF excerpt matching the ARIPS arm chain from base_link to tool0
ARIPS_ARM_URDF = """<?xml version="1.0"?>
<robot name="arips">
  <link name="base_link"/>
  <link name="link_0"/>
  <link name="link_1"/>
  <link name="link_2"/>
  <link name="link_3"/>
  <link name="tool0"/>
  <joint name="joint_slider" type="prismatic">
    <origin xyz="0.14 0.135 0.292" rpy="0 0 1.5708"/>
    <axis xyz="0 0 1"/>
    <parent link="base_link"/>
    <child link="link_0"/>
    <limit lower="0.0" upper="0.871" effort="1" velocity="1"/>
  </joint>
  <joint name="joint_2" type="revolute">
    <origin xyz="-0.0962 0 0.06555" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <parent link="link_0"/>
    <child link="link_1"/>
    <limit lower="-2.26893" upper="2.26893" effort="1" velocity="1"/>
  </joint>
  <joint name="joint_3" type="revolute">
    <origin xyz="-0.17 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <parent link="link_1"/>
    <child link="link_2"/>
    <limit lower="-2.44346" upper="2.44346" effort="1" velocity="1"/>
  </joint>
  <joint name="joint_4" type="revolute">
    <origin xyz="-0.15 0 -0.0512" rpy="0 0 -1.5708"/>
    <axis xyz="0 0 -1"/>
    <parent link="link_2"/>
    <child link="link_3"/>
    <limit lower="-3.14159" upper="3.14159" effort="1" velocity="1"/>
  </joint>
  <joint name="tool0_joint" type="fixed">
    <origin xyz="0 0 -0.3" rpy="0 3.141592653589793 0"/>
    <parent link="link_3"/>
    <child link="tool0"/>
  </joint>
</robot>
"""

ARM_JOINTS = ['joint_slider', 'joint_2', 'joint_3', 'joint_4']


def _make_scara():
    return ScaraKinematics.from_urdf(
        ARIPS_ARM_URDF,
        'base_link',
        'tool0',
        ARM_JOINTS,
        limit_overrides={'joint_4': (-2.0944, 2.0944)},
    )


def test_scara_ik_fk_roundtrip_both_branches():
    scara = _make_scara()
    assert scara.elbow_joint == 'joint_3'
    assert scara.limits['joint_4'] == (-2.0944, 2.0944)

    for xyz, yaw in (
        ([0.34, -0.10, 0.85], -math.pi / 2.0),
        ([0.38, -0.10, 0.85], -math.pi / 2.0),
        ([0.25, -0.05, 0.70], -math.pi / 2.0),
        ([0.34, -0.15, 0.60], -1.2),
    ):
        rot = quaternion_to_matrix(*tool_down_quaternion(yaw))
        sols = scara.solve_all(xyz, rot)
        assert set(sols.keys()) == {1, -1}
        assert sols[1]['joint_3'] > 0.0
        assert sols[-1]['joint_3'] < 0.0
        for sign, joints in sols.items():
            fk_xyz, fk_rot = scara.fk(joints)
            np.testing.assert_allclose(fk_xyz, xyz, atol=1e-6)
            np.testing.assert_allclose(fk_rot, rot, atol=1e-5)


def test_scara_ik_respects_joint_limits_and_reach():
    scara = _make_scara()
    rot = quaternion_to_matrix(*tool_down_quaternion(-math.pi / 2.0))

    # Only positive elbow fits joint_2 limits at (0.34, 0.04, 0.85)
    sols = scara.solve_all([0.34, 0.04, 0.85], rot)
    assert list(sols.keys()) == [1]

    # Outside max horizontal reach (0.17 + 0.15 = 0.32 m from shoulder (0.14, 0.0388))
    assert scara.solve_all([0.50, 0.04, 0.85], rot) == {}

    # Outside slider height range
    assert scara.solve_all([0.34, -0.10, 1.20], rot) == {}

    # Tilted tool orientation cannot be achieved by vertical SCARA
    assert scara.solve_all([0.34, -0.10, 0.85], np.eye(3)) == {}


def test_scara_ik_straight_arm_valid_for_both_signs():
    scara = _make_scara()
    # Exact full-extension pose (joint_3 == 0.0) computed from FK
    xyz, rot = scara.fk({'joint_slider': 0.84, 'joint_2': 1.5, 'joint_3': 0.0, 'joint_4': 0.0})
    sols = scara.solve_all(xyz, rot)
    assert set(sols.keys()) == {1, -1}
    assert sols[1]['joint_3'] == pytest.approx(0.0, abs=1e-6)
    assert sols[-1]['joint_3'] == pytest.approx(0.0, abs=1e-6)


def test_select_stereo_plan_keeps_starting_sign():
    j_pos_1 = {'joint_3': 1.4}
    j_neg_1 = {'joint_3': -1.4}
    j_pos_2 = {'joint_3': 1.0}
    j_neg_2 = {'joint_3': -1.0}
    first = [
        (0.04, np.array([0.34, -0.1, 0.85]), {1: j_pos_1, -1: j_neg_1}),
        (-0.04, np.array([0.42, -0.1, 0.85]), {1: j_pos_1, -1: j_neg_1}),
    ]
    second = {1: j_pos_2, -1: j_neg_2}

    plan_pos = select_stereo_plan(first, second, start_sign=1)
    assert plan_pos.elbow_sign == 1
    assert plan_pos.flipped is False
    assert plan_pos.offset == pytest.approx(0.04)
    assert plan_pos.first_joints is j_pos_1
    assert plan_pos.second_joints is j_pos_2

    plan_neg = select_stereo_plan(first, second, start_sign=-1)
    assert plan_neg.elbow_sign == -1
    assert plan_neg.flipped is False
    assert plan_neg.offset == pytest.approx(0.04)
    assert plan_neg.first_joints is j_neg_1
    assert plan_neg.second_joints is j_neg_2


def test_select_stereo_plan_prefers_alt_offset_over_flip():
    j_pos_alt = {'joint_3': 1.2}
    j_neg_pri = {'joint_3': -1.3}
    j_pos_2 = {'joint_3': 1.0}
    j_neg_2 = {'joint_3': -1.0}
    first = [
        (0.04, np.array([0.34, -0.1, 0.85]), {-1: j_neg_pri}),
        (-0.04, np.array([0.42, -0.1, 0.85]), {1: j_pos_alt}),
    ]
    second = {1: j_pos_2, -1: j_neg_2}

    plan = select_stereo_plan(first, second, start_sign=1)
    assert plan.elbow_sign == 1
    assert plan.flipped is False
    assert plan.offset == pytest.approx(-0.04)
    assert plan.first_joints is j_pos_alt
    assert plan.second_joints is j_pos_2


def test_select_stereo_plan_flips_before_first_pose_when_needed():
    j_neg_1 = {'joint_3': -1.4}
    j_neg_2 = {'joint_3': -1.0}
    first = [
        (0.04, np.array([0.34, -0.1, 0.85]), {1: {'joint_3': 1.4}, -1: j_neg_1}),
        (-0.04, np.array([0.42, -0.1, 0.85]), {}),
    ]
    # pre_grasp only reachable in negative branch
    second = {-1: j_neg_2}

    plan = select_stereo_plan(first, second, start_sign=1)
    assert plan.elbow_sign == -1
    assert plan.flipped is True
    assert plan.first_joints is j_neg_1
    assert plan.second_joints is j_neg_2


def test_select_stereo_plan_rejects_mismatched_branches():
    first = [
        (0.04, np.array([0.34, -0.1, 0.85]), {1: {'joint_3': 1.4}}),
        (-0.04, np.array([0.42, -0.1, 0.85]), {1: {'joint_3': 1.2}}),
    ]
    second = {-1: {'joint_3': -1.0}}

    assert select_stereo_plan(first, second, start_sign=1) is None
    assert select_stereo_plan(first, second, start_sign=-1) is None


def test_select_common_branch_and_elbow_sign_of():
    assert elbow_sign_of(0.0) == 1
    assert elbow_sign_of(0.5) == 1
    assert elbow_sign_of(-0.001) == -1

    res = select_common_branch([{1: 'a+', -1: 'a-'}, {1: 'b+', -1: 'b-'}], start_sign=-1)
    assert res == (-1, ['a-', 'b-'])
    res_flip = select_common_branch([{1: 'a+'}, {1: 'b+', -1: 'b-'}], start_sign=-1)
    assert res_flip == (1, ['a+', 'b+'])
    assert select_common_branch([{1: 'a+'}, {-1: 'b-'}], start_sign=1) is None


class _FakeLogger:
    def info(self, msg):
        pass

    def warning(self, msg):
        pass


class _FakeGraspNode:
    def __init__(self, scara, start_elbow=1.5, branch_filter=None):
        self._scara = scara
        self._start_elbow = start_elbow
        self._branch_filter = branch_filter
        self.events = []
        self._params = {
            'stereo_offset': 0.04,
            'stereo_settle_s': 0.0,
            'tool_frame': 'tool0',
            'elbow_joint': 'joint_3',
            'base_frame': 'base_link',
            'grasp_model': 'grconvnet_cornell',
            'pick_approach': 0.03,
            'pick_depth': 0.01,
            'claw_open': 0.4,
            'claw_closed': 0.0,
        }

    def p(self, name):
        return self._params[name]

    def get_logger(self):
        return _FakeLogger()

    def elbow_sign(self):
        return elbow_sign_of(self._start_elbow)

    def tool_pose(self, xyz, yaw):
        return (np.asarray(xyz, dtype=np.float64), float(yaw))

    def compute_ik_branches(self, pose):
        xyz, yaw = pose
        self.events.append(('ik', tuple(np.round(xyz, 4))))
        rot = quaternion_to_matrix(*tool_down_quaternion(yaw))
        branches = self._scara.solve_all(xyz, rot)
        if self._branch_filter is not None:
            branches = self._branch_filter(xyz, branches)
        return branches

    def move_joints(self, joints, what, elbow_sign=None, stop=None):
        self.events.append(('move', dict(joints), elbow_sign))

    def capture_wrist(self, settle):
        return SimpleNamespace(
            image=np.zeros((8, 8, 3), dtype=np.uint8),
            header=SimpleNamespace(frame_id='wrist_cam_link', stamp=None),
        )

    def trigger_stereo_first(self):
        self.events.append(('trigger_first',))

    def trigger_stereo_second(self):
        self.events.append(('trigger_second',))
        return SimpleNamespace(header=SimpleNamespace(frame_id='base_link', stamp=None))


def test_pipeline_precomputes_both_stereo_iks_before_moving():
    scara = _make_scara()
    # Start in negative elbow configuration; both stereo poses at (0.38, -0.10, 0.85)
    # and (0.34, -0.10, 0.85) have valid + and - solutions.
    node = _FakeGraspNode(scara, start_elbow=-1.2)
    pipeline = GraspPipeline(node)
    pipeline.detection = Detection(
        image=np.zeros((16, 16, 3), dtype=np.uint8),
        crop=(0, 0, 16, 16),
        masks=np.ones((1, 16, 16), dtype=bool),
        scores=np.array([0.9], dtype=np.float32),
        boxes=np.array([[0, 0, 16, 16]], dtype=np.float32),
        depth_m=np.ones((16, 16), dtype=np.float32),
        K=np.eye(3),
        camera_frame='kinect',
        stamp=None,
        targets=GraspTargets(
            preliminary=np.array([0.38, -0.10, 0.75]),
            pre_grasp=np.array([0.38, -0.10, 0.85]),
            num_points=10,
        ),
        yaw=-math.pi / 2.0,
    )

    plan = pipeline.plan_stereo_moves(
        pipeline.detection.targets.pre_grasp, pipeline.detection.yaw, 0.04)
    assert plan.elbow_sign == -1
    assert plan.flipped is False
    assert plan.first_joints['joint_3'] < 0.0
    assert plan.second_joints['joint_3'] < 0.0

    # Stop right after trigger_second so we test the full motion sequence without PointCloud2
    node.events.clear()
    node.trigger_stereo_second = lambda: (_ for _ in ()).throw(RuntimeError('stop_after_stereo'))
    with pytest.raises(RuntimeError, match='stop_after_stereo'):
        pipeline.move_to_pregrasp_and_match()

    kinds = [e[0] for e in node.events]
    # All IK calls happen strictly before the first move, and no IK call happens between moves
    first_move_idx = kinds.index('move')
    assert all(k == 'ik' for k in kinds[:first_move_idx])
    assert 'ik' not in kinds[first_move_idx:]

    moves = [e for e in node.events if e[0] == 'move']
    assert len(moves) == 2
    first_move_joints, first_lock = moves[0][1], moves[0][2]
    second_move_joints, second_lock = moves[1][1], moves[1][2]
    assert first_lock is None
    assert second_lock == -1
    assert first_move_joints['joint_3'] < 0.0
    assert second_move_joints['joint_3'] < 0.0


def test_pipeline_flips_only_before_first_pose_and_never_moves_if_no_shared_branch():
    scara = _make_scara()
    # At (0.34, 0.04, 0.85) only +1 is within joint_2 limits. Start at -1 -> must flip to +1
    # before first stereo pose, then keep +1 for second stereo pose.
    node = _FakeGraspNode(scara, start_elbow=-1.2)
    pipeline = GraspPipeline(node)
    plan = pipeline.plan_stereo_moves(np.array([0.34, 0.04, 0.85]), -math.pi / 2.0, 0.04)
    assert plan.elbow_sign == 1
    assert plan.flipped is True
    assert plan.first_joints['joint_3'] > 0.0
    assert plan.second_joints['joint_3'] > 0.0

    # Now filter so pre_grasp only has +1 and offset poses only have -1 -> must raise BEFORE move
    def conflicting_filter(xyz, branches):
        if abs(xyz[0] - 0.38) < 1e-3:
            return {k: v for k, v in branches.items() if k == 1}
        return {k: v for k, v in branches.items() if k == -1}

    node2 = _FakeGraspNode(scara, start_elbow=1.2, branch_filter=conflicting_filter)
    pipeline2 = GraspPipeline(node2)
    with pytest.raises(RosError, match='same SCARA elbow configuration'):
        pipeline2.plan_stereo_moves(np.array([0.38, -0.10, 0.85]), -math.pi / 2.0, 0.04)
    assert not any(e[0] == 'move' for e in node2.events)
