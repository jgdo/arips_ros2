import math
from types import SimpleNamespace

import numpy as np
import pytest

from object_grasping.geometry import GraspTargets, PickPose, quaternion_to_matrix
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

    def slider_diagnosis(self, pose):
        xyz, yaw = pose
        rot = quaternion_to_matrix(*tool_down_quaternion(yaw))
        required = self._scara.required_slider(xyz, rot)
        if required is None:
            return None
        return required, self._scara.slider_limits

    def compute_ik_branches(self, pose):
        xyz, yaw = pose
        self.events.append(('ik', tuple(np.round(xyz, 4))))
        rot = quaternion_to_matrix(*tool_down_quaternion(yaw))
        branches = self._scara.solve_all(xyz, rot)
        if self._branch_filter is not None:
            branches = self._branch_filter(xyz, branches)
        return branches

    def set_claw(self, position, stop=None):
        self.events.append(('claw', position))
        return position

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


def test_scara_required_slider_diagnoses_height_failures():
    scara = _make_scara()
    rot = quaternion_to_matrix(*tool_down_quaternion(-math.pi / 2.0))
    low, high = scara.slider_limits
    assert low <= scara.required_slider([0.38, -0.10, 0.85], rot) <= high
    assert scara.required_slider([0.38, -0.10, 0.95], rot) > high
    assert scara.required_slider([0.38, -0.10, 0.85], np.eye(3)) is None


def test_pipeline_lowers_pregrasp_when_only_slider_height_blocks_it():
    scara = _make_scara()
    node = _FakeGraspNode(scara, start_elbow=1.2)
    pipeline = GraspPipeline(node)
    # Requested 0.90 m needs joint_slider > 0.871; object top at 0.75 m, so the
    # arm may lower to at most 0.80 m (5 cm above the object).
    plan = pipeline.plan_stereo_moves(
        np.array([0.38, -0.10, 0.90]), -math.pi / 2.0, 0.04, object_z=0.75)
    assert plan.height_lowered is True
    assert plan.second_xyz[2] == pytest.approx(0.877, abs=0.002)
    assert plan.second_xyz[2] >= 0.80
    assert plan.second_joints['joint_slider'] <= scara.slider_limits[1] + 1e-9
    assert pipeline.pregrasp_height_lowered is True
    assert 'only because of its height (joint_slider limit)' in pipeline.pregrasp_note

    # The requested height is used unchanged whenever it is reachable.
    plan = pipeline.plan_stereo_moves(
        np.array([0.38, -0.10, 0.85]), -math.pi / 2.0, 0.04, object_z=0.75)
    assert plan.height_lowered is False
    assert plan.second_xyz[2] == pytest.approx(0.85)
    assert pipeline.pregrasp_height_lowered is False


def test_pipeline_height_fallback_reports_when_even_5cm_is_too_high():
    scara = _make_scara()
    node = _FakeGraspNode(scara, start_elbow=1.2)
    pipeline = GraspPipeline(node)
    with pytest.raises(RosError, match='only because of its height'):
        pipeline.plan_stereo_moves(
            np.array([0.38, -0.10, 0.95]), -math.pi / 2.0, 0.04, object_z=0.85)


def test_pipeline_does_not_lower_pregrasp_for_non_height_failures():
    scara = _make_scara()
    node = _FakeGraspNode(scara, start_elbow=1.2)
    pipeline = GraspPipeline(node)
    # x=0.50 is beyond horizontal reach; the slider value itself is in range.
    with pytest.raises(RosError, match='pre-grasp pose is unreachable'):
        pipeline.plan_stereo_moves(
            np.array([0.50, -0.10, 0.85]), -math.pi / 2.0, 0.04, object_z=0.75)
    assert pipeline.pregrasp_height_lowered is False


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


def test_pick_lowers_above_pose_when_only_slider_height_blocks_it():
    scara = _make_scara()
    node = _FakeGraspNode(scara, start_elbow=1.2)
    pipeline = GraspPipeline(node)
    # Above pose at 0.86 + 0.03 = 0.89 m needs joint_slider > 0.871, while
    # the pick pose (0.86 m) and below pose (0.85 m) are reachable.
    pipeline.pick_pose = PickPose(
        position=np.array([0.38, -0.10, 0.86]), yaw=-math.pi / 2.0,
        num_points=10, near_center=True)
    closed = pipeline.pick()
    assert closed == pytest.approx(node.p('claw_closed'))
    assert pipeline.above_pick_height_lowered is True
    assert 'only because of its height (joint_slider limit)' in pipeline.above_pick_note
    moves = [e[1] for e in node.events if e[0] == 'move']
    assert len(moves) == 3  # above, below, lift to the same lowered above pose
    assert moves[0]['joint_slider'] <= scara.slider_limits[1] + 1e-9
    assert moves[0]['joint_slider'] == pytest.approx(
        scara.slider_limits[1], abs=0.002)
    assert moves[0] == moves[2]
    assert moves[1]['joint_slider'] < moves[0]['joint_slider']


def test_pick_keeps_requested_above_pose_when_reachable():
    scara = _make_scara()
    node = _FakeGraspNode(scara, start_elbow=1.2)
    pipeline = GraspPipeline(node)
    pipeline.pick_pose = PickPose(
        position=np.array([0.38, -0.10, 0.80]), yaw=-math.pi / 2.0,
        num_points=10, near_center=True)
    pipeline.pick()
    assert pipeline.above_pick_height_lowered is False
    moves = [e[1] for e in node.events if e[0] == 'move']
    expected = scara.solve_all(
        [0.38, -0.10, 0.83], quaternion_to_matrix(*tool_down_quaternion(-math.pi / 2.0)))
    assert moves[0]['joint_slider'] == pytest.approx(
        expected[1]['joint_slider'] if 1 in expected else
        expected[-1]['joint_slider'])


def test_pick_reports_height_only_failure_of_above_pose():
    scara = _make_scara()
    node = _FakeGraspNode(scara, start_elbow=1.2)
    pipeline = GraspPipeline(node)
    # Even the pick pose height itself (floor for lowering) is above the slider limit.
    pipeline.pick_pose = PickPose(
        position=np.array([0.38, -0.10, 0.89]), yaw=-math.pi / 2.0,
        num_points=10, near_center=True)
    with pytest.raises(RosError, match='above the pick pose could not be reached only '
                                       'because of its height'):
        pipeline.pick()
    assert not any(e[0] in ('move', 'claw') for e in node.events)


def test_pick_does_not_lower_above_pose_for_non_height_failures():
    scara = _make_scara()
    node = _FakeGraspNode(scara, start_elbow=1.2)
    pipeline = GraspPipeline(node)
    # x=0.50 is beyond horizontal reach; the slider value is in range.
    pipeline.pick_pose = PickPose(
        position=np.array([0.50, -0.10, 0.80]), yaw=-math.pi / 2.0,
        num_points=10, near_center=True)
    with pytest.raises(RosError, match='pose above the pick pose is unreachable'):
        pipeline.pick()
    assert pipeline.above_pick_height_lowered is False
    assert not any(e[0] in ('move', 'claw') for e in node.events)
