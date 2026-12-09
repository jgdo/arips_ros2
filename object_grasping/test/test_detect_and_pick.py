from unittest.mock import Mock, call, sentinel

import pytest

from object_grasping.pipeline import GraspPipeline, GraspResult
from object_grasping.ros_interface import RosError, StopRequested, StopToken


@pytest.mark.parametrize('failure, expected_error', [
    (None, None),
    ('detect', 'No object found'),
    ('stereo', 'Stereo capture failed'),
    ('pose', 'No pick pose: No stereo points on the object'),
    ('pick', 'Pick motion failed'),
    ('stop after detection', 'Stopped'),
    ('stop after correspondence', 'Stopped'),
    ('stop after grasp', 'Stopped'),
])
def test_detect_and_pick_runs_only_until_first_failure(failure, expected_error):
    pipeline = GraspPipeline(Mock())
    pipeline.wrist = sentinel.old_wrist
    pipeline.pick_pose = sentinel.old_pose
    steps = Mock()
    pipeline.detect = steps.detect
    pipeline.move_to_pregrasp_and_match = steps.stereo
    pipeline.pick = steps.pick
    progress = Mock()
    stop = StopToken()
    crop = (10, 20, 30, 40)
    grasp = GraspResult(sentinel.wrist_image, sentinel.correspondence)

    def detect(*args, **kwargs):
        assert pipeline.wrist is None
        assert pipeline.pick_pose is None
        if failure == 'detect':
            raise RosError(expected_error)
        return sentinel.detection

    def stereo(*args, stage, stop):
        if failure == 'stereo':
            raise RosError(expected_error)
        stage('correspondence', sentinel.match)
        stop.check()
        pipeline.wrist = sentinel.new_wrist
        if failure == 'pose':
            grasp.pick_error = 'No stereo points on the object'
        else:
            pipeline.pick_pose = grasp.pick = sentinel.new_pose
        return grasp

    steps.detect.side_effect = detect
    steps.stereo.side_effect = stereo
    steps.pick.return_value = 0.22

    def stage(name, result):
        if failure == f'stop after {name}':
            stop.request()

    steps.stage.side_effect = stage
    if failure == 'pick':
        steps.pick.side_effect = RosError(expected_error)

    args = (sentinel.image, crop, 'tape', progress)
    kwargs = {'stage': steps.stage, 'stop': stop}
    if expected_error is None:
        assert pipeline.detect_and_pick(*args, **kwargs) == 0.22
    else:
        error = StopRequested if expected_error == 'Stopped' else RosError
        with pytest.raises(error, match=expected_error):
            pipeline.detect_and_pick(*args, **kwargs)

    expected_calls = [call.detect(sentinel.image, crop, 'tape', progress, stop=stop)]
    if failure != 'detect':
        expected_calls.append(call.stage('detection', sentinel.detection))
    if failure not in ('detect', 'stop after detection'):
        expected_calls.append(call.stereo(progress, **kwargs))
    if failure not in ('detect', 'stop after detection', 'stereo'):
        expected_calls.append(call.stage('correspondence', sentinel.match))
    if failure not in ('detect', 'stop after detection', 'stereo', 'stop after correspondence'):
        expected_calls.append(call.stage('grasp', grasp))
    if failure in (None, 'pick'):
        expected_calls.append(call.pick(progress, stop=stop))
    assert steps.mock_calls == expected_calls
    assert pipeline.wrist is None
    assert pipeline.pick_pose is None


def test_reset_arm_releases_claw_before_moving():
    node = Mock()
    node.p.return_value = 0.4  # claw_open
    node.set_claw.return_value = 0.4
    pipeline = GraspPipeline(node)
    pipeline.reset_arm()
    # The claw must be opened (released) strictly before the arm moves.
    names = [entry[0] for entry in node.mock_calls]
    assert names.index('set_claw') < names.index('move_reset')
    node.set_claw.assert_called_once_with(0.4, stop=None)
    node.move_reset.assert_called_once_with(stop=None)


def test_reset_arm_does_not_move_when_release_is_stopped():
    node = Mock()
    node.p.return_value = 0.4
    pipeline = GraspPipeline(node)
    stop = StopToken()
    stop.request()
    with pytest.raises(StopRequested):
        pipeline.reset_arm(stop=stop)
    node.move_reset.assert_not_called()
