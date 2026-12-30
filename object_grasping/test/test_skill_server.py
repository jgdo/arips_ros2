"""Skills with a fake robot: order of motions, failures as messages, cancel and busy."""

import math
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from arips_object_grasping_msgs.action import DriveToViewpoint, LocateObject
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point32, PoseStamped
from std_msgs.msg import Header

from object_grasping import skill_server
from object_grasping.ros_interface import RosError, StopRequested, StopToken
from object_grasping.skill_server import SKILLS, SkillServer, skill_text
from object_grasping.table import Costmap

PARAMS = {
    'claw_hold_min': 0.03, 'claw_hold_open_margin': 0.05, 'claw_open': 0.4,
    'viewpoint_min_distance': 0.7, 'viewpoint_max_distance': 1.2, 'jpeg_quality': 85,
    'docked_tilt': -math.pi / 2, 'tilt_tolerance': 0.03, 'map_frame': 'map',
    'kinect_timeout_s': 0.1, 'kinect_image_topic': '/image'}
FOOTPRINT = np.array([[.1, -.2], [.1, .2], [-.3, .2], [-.3, -.2]])
IDENTITY = np.eye(3), np.zeros(3)


class Robot:
    """Node and pipeline in one; every motion is recorded in calls. fail: {call: error}."""

    def __init__(self):
        self.p = PARAMS.__getitem__
        self.calls, self.fail = [], {}
        self.folded, self.tilt, self.claw = True, -math.pi / 2, 0.0
        self.grip = 0.27  # claw position after closing
        self.lost_after = None  # call after which the object drops
        self.arrived, self.dock = True, SimpleNamespace(
            x=1.0, y=2.0, yaw=0.0, docked=True, rejected=['edge 1: wall'])
        self.detection = self.wrist = self.pick_pose = None
        self.masks, self.scores, self.depth = [], [], np.ones((40, 40))
        self.errors = []
        self.kinect = SimpleNamespace(wait_received_after=lambda t, timeout: SimpleNamespace(
            image=np.zeros((40, 40, 3), np.uint8), header=Header(frame_id='camera')))
        self.pick_grasp = SimpleNamespace(pick=object(), pick_error='')

    def _call(self, name):
        self.calls.append(name)
        error = self.fail.get(name)
        if error is not None:
            raise error
        if name == self.lost_after:
            self.claw = 0.0

    # node
    def get_logger(self):
        return SimpleNamespace(info=lambda text: None, warning=lambda text: None,
                               error=self.errors.append)

    def get_clock(self):
        return SimpleNamespace(now=lambda: SimpleNamespace(to_msg=Time))

    def claw_position(self):
        return self.claw

    def kinect_tilt(self):
        return self.tilt

    def check_arm_folded(self):
        if not self.folded:
            raise RosError('The arm is not folded. Press "Reset arm" first')

    def move_reset(self, stop=None):
        self._call('fold')
        self.folded = True

    def tilt_kinect(self, tilt, stop=None):
        self._call('tilt')
        self.tilt = tilt
        return tilt

    def drive_to(self, x, y, yaw, stop=None):
        assert self.folded and self.tilt == -math.pi / 2
        self._call('drive')

    def robot_pose(self, frame):
        return 0.0, 0.0, 0.0

    def footprint(self):
        return FOOTPRINT

    def grab_costmap(self):
        return Costmap(np.zeros((160, 160), np.uint8), 0.05, (-4.0, -4.0))

    def lookup(self, target, source, stamp=None):
        return (np.eye(3), np.array([0.0, 1.0, 0.0])) if source == 'shifted' else IDENTITY

    def base_in_map(self, stamp=None):
        return IDENTITY

    # pipeline
    def clear_table(self):
        self.arrived = False
        self.calls.append('clear')

    def detect(self, image, crop, prompt, progress, stop, choose):
        if not self.masks:
            raise RosError(f'No "{prompt}" found in the crop')
        self.detection = SimpleNamespace(
            masks=np.array(self.masks), scores=np.array(self.scores), depth_m=self.depth,
            K=np.array([[10.0, 0, 20], [0, 10, 20], [0, 0, 1]]), crop=crop,
            camera_frame='camera', stamp=Time())
        self.detection.selected = choose(self.detection)
        self.detection.mask = self.detection.masks[self.detection.selected]
        self.detection.points = np.array([[0.1 * self.detection.selected, 0.0, 1.0]])
        return self.detection

    def find_table(self, progress):
        self._call('table')
        return SimpleNamespace(height=0.75)

    def find_dock_pose(self, progress):
        self._call('dock pose')
        return self.dock

    def drive_and_dock(self, progress, stop):
        assert self.folded and self.tilt == -math.pi / 2
        self._call('dock')
        return SimpleNamespace(gap=0.01, turn=0.0, ahead=0.12, left=-0.045)

    def detect_again(self, progress, stop):
        self._call('detect again')

    def move_to_pregrasp_and_match(self, progress, stop):
        self.folded = False
        self._call('pregrasp')
        return self.pick_grasp

    def pick(self, progress, stop):
        progress('Moving above the object ...')
        self._call('above')
        progress('Moving down ...')
        self._call('down')
        self.claw = self.grip
        progress('Lifting ...')
        self._call('lift')
        return self.grip

    def release(self, progress=None, stop=None):
        self._call('open')
        self.claw = 0.4
        return self.claw


@pytest.fixture
def robot(monkeypatch):
    monkeypatch.setattr(skill_server, 'FOLD_RETRY_S', 0.01)
    return Robot()


def run(robot, name, stop=None, server=None, **goal):
    result = SKILLS[name].Result()
    server = server or SkillServer(robot, robot)
    outcome = server.run(name, SKILLS[name].Goal(**goal), result, lambda text: None,
                         stop or StopToken())
    assert result.success == (outcome == 'succeeded') and result.message
    return outcome, result


def test_every_skill_has_a_method():
    for name in SKILLS:
        assert callable(getattr(SkillServer, name))


@pytest.mark.parametrize('claw, holding', [(0.0, False), (0.02, False), (0.27, True),
                                           (0.08, True), (0.4, False), (0.36, False)])
def test_holding_is_between_closed_and_open(robot, claw, holding):
    robot.claw = claw
    outcome, result = run(robot, 'prepare_drive')
    assert outcome == 'succeeded' and result.holding == holding
    assert robot.calls == []  # nothing to do


def test_prepare_drive_folds_and_tilts_without_opening_the_claw(robot):
    robot.folded, robot.tilt, robot.claw = False, -0.8, 0.27
    outcome, result = run(robot, 'prepare_drive')
    assert outcome == 'succeeded' and result.holding
    assert robot.calls == ['fold', 'tilt']


def viewpoint_goal():
    goal = DriveToViewpoint.Goal()
    goal.target.header.frame_id = 'map'
    goal.target.point.x = 1.5
    return {'target': goal.target}


@pytest.mark.parametrize('broken', ['fold', 'tilt'])
@pytest.mark.parametrize('skill', ['prepare_drive', 'drive_to_viewpoint', 'dock_at_object'])
def test_no_drive_if_folding_or_tilting_fails(robot, broken, skill):
    robot.folded, robot.tilt = False, -0.8
    robot.fail[broken] = RosError('it is stuck')
    outcome, result = run(robot, skill, **(
        viewpoint_goal() if skill == 'drive_to_viewpoint' else {}))
    assert outcome == 'aborted' and 'it is stuck' in result.message
    assert 'drive' not in robot.calls and 'dock' not in robot.calls
    if skill == 'drive_to_viewpoint':  # known although the drive failed
        assert result.pose_found and result.distance > 0
        assert 'clear' not in robot.calls  # the robot stands where it saw the object


def test_folding_is_tried_twice(robot):
    """MoveIt refuses a motion right after a failed one, while the arm still moves."""
    robot.folded = False
    robot.fail['fold'] = RosError('start point deviates')
    original = robot.move_reset

    def move_reset(stop=None):
        try:
            original(stop)
        finally:
            robot.fail.clear()

    robot.move_reset = move_reset
    outcome, _ = run(robot, 'prepare_drive')
    assert outcome == 'succeeded' and robot.calls == ['fold', 'fold']


def test_a_fold_that_does_not_arrive_prevents_the_drive(robot):
    robot.folded = False
    robot.move_reset = lambda stop: robot.calls.append('fold')
    outcome, result = run(robot, 'drive_to_viewpoint', **viewpoint_goal())
    assert outcome == 'aborted' and 'still not folded' in result.message
    assert robot.calls == ['fold']


def test_drive_to_viewpoint_forgets_the_object_before_driving(robot):
    robot.detection = object()
    outcome, result = run(robot, 'drive_to_viewpoint', **viewpoint_goal())
    assert outcome == 'succeeded' and robot.calls == ['clear', 'drive']
    assert robot.detection is None and not robot.arrived
    pose = result.pose.pose
    assert result.pose.header.frame_id == 'map'
    assert math.dist((pose.position.x, pose.position.y), (1.5, 0)) == \
        pytest.approx(result.distance)


def test_viewpoint_inputs_are_converted_to_the_map(robot):
    goal = viewpoint_goal()
    goal['target'].header.frame_id = 'shifted'
    goal['furniture'] = DriveToViewpoint.Goal().furniture
    goal['furniture'].points = [Point32(x=1.4, y=-.1), Point32(x=1.6), Point32(x=1.5, y=.1)]
    _, first = run(robot, 'drive_to_viewpoint', **goal)
    x, y = first.pose.pose.position.x, first.pose.pose.position.y
    assert math.dist((x, y), (1.5, 1.0)) == pytest.approx(first.distance)
    _, second = run(robot, 'drive_to_viewpoint', tried=[first.pose], **goal)
    assert math.dist((x, y), (second.pose.pose.position.x, second.pose.pose.position.y)) > 0.3
    everywhere = []
    for px in np.arange(0, 3, 0.2):
        for py in np.arange(-0.5, 2.5, 0.2):
            everywhere.append(PoseStamped())
            everywhere[-1].pose.position.x, everywhere[-1].pose.position.y = px, py
    robot.calls.clear()
    outcome, last = run(robot, 'drive_to_viewpoint', tried=everywhere, **goal)
    assert outcome == 'aborted' and not last.pose_found and robot.calls == []


def mask(x, y):
    result = np.zeros((40, 40), bool)
    result[y:y + 2, x:x + 2] = True
    return result


def locate(robot, expected_x=None, **kwargs):
    goal = LocateObject.Goal()
    if expected_x is not None:
        goal.expected.header.frame_id = 'map'
        goal.expected.point.x = expected_x
    return run(robot, 'locate_object', prompt='cube', expected=goal.expected, **kwargs)


def test_locate_uses_the_hit_closest_to_the_expected_position(robot):
    robot.masks, robot.scores = [mask(5, 20), mask(20, 20), mask(33, 20)], [.9, .8, .7]
    outcome, result = locate(robot, expected_x=1.3)
    assert outcome == 'succeeded' and result.score == pytest.approx(0.7)
    assert result.hits == 3 and result.table_found
    assert bytes(result.image.data[:2]) == b'\xff\xd8'
    region = result.region
    assert (region.x_offset, region.y_offset, region.width, region.height) == (33, 20, 2, 2)
    assert locate(robot)[1].score == pytest.approx(0.9)
    robot.depth[:, :15] = 0  # the best one has no depth
    assert locate(robot)[1].score == pytest.approx(0.8)
    robot.depth[:] = 0
    outcome, result = locate(robot)
    assert outcome == 'aborted' and 'without a valid depth' in result.message
    assert result.hits == 3


def test_locate_without_a_table_is_a_success(robot):
    robot.masks, robot.scores = [mask(20, 20)], [.9]
    robot.fail['table'] = RosError('no surface')
    outcome, result = locate(robot, expected_x=0.9)
    assert outcome == 'succeeded' and not result.table_found
    assert 'no surface' in result.message and 'may be another object' in result.message


@pytest.mark.parametrize('tilt, hint', [(-90, 'straight down, tilt it to about -45'),
                                        (-45, 'is tilted to -45 deg')])
def test_nothing_found(robot, tilt, hint):
    robot.tilt = math.radians(tilt)
    outcome, result = locate(robot)
    assert outcome == 'aborted' and 'No "cube" found in the Kinect image' in result.message
    assert hint in result.message and len(result.image.data) and result.hits == 0
    assert result.region.width == 0


@pytest.mark.parametrize('angle', [-91.0, 1.0, 30.0, math.nan])
def test_tilt_outside_of_the_limits(robot, angle):
    outcome, result = run(robot, 'tilt_kinect', tilt_deg=angle)
    assert outcome == 'aborted' and robot.calls == [] and result.tilt_deg == pytest.approx(-90)


def test_tilt(robot):
    outcome, result = run(robot, 'tilt_kinect', tilt_deg=-45.0)
    assert outcome == 'succeeded' and result.tilt_deg == pytest.approx(-45)


def test_dock(robot):
    robot.folded, robot.tilt = False, -0.8
    outcome, result = run(robot, 'dock_at_object')
    assert outcome == 'succeeded' and result.docked
    assert robot.calls == ['dock pose', 'fold', 'tilt', 'dock']
    assert 'to the right' in result.message and 'edge 1: wall' in result.message
    robot.fail['dock'], robot.dock = RosError('no path'), None
    robot.find_dock_pose = lambda progress: SimpleNamespace(x=1, y=2, yaw=0)
    outcome, result = run(robot, 'dock_at_object')
    assert outcome == 'aborted' and 'no path. Use drive_to_viewpoint' in result.message
    assert result.pose.pose.position.y == 2


def test_pick(robot):
    outcome, result = run(robot, 'pick_object')
    assert outcome == 'succeeded' and result.arm_folded and result.failed_stage == ''
    assert result.claw_position == pytest.approx(0.27)
    assert robot.calls == ['detect again', 'pregrasp', 'above', 'down', 'lift', 'fold']
    robot.calls.clear()
    robot.claw, robot.folded = 0.0, False  # as after a cancel
    assert run(robot, 'pick_object')[0] == 'succeeded'
    assert robot.calls[:2] == ['fold', 'detect again']


@pytest.mark.parametrize('broken, stage', [
    ('detect again', 'detect'), ('pregrasp', 'approach'), ('above', 'approach'),
    ('down', 'grasp'), ('lift', 'lift')])
def test_failed_pick_opens_the_claw_and_folds_the_arm(robot, broken, stage):
    robot.fail[broken] = RosError('bad luck')
    outcome, result = run(robot, 'pick_object')
    assert outcome == 'aborted' and result.failed_stage == stage
    again = 'drive_to_viewpoint, locate' if stage == 'detect' else 'can be repeated'
    assert 'bad luck' in result.message and again in result.message
    assert result.arm_folded and robot.folded and robot.claw == 0.4
    assert robot.calls[robot.calls.index('open'):] == (
        ['open'] if stage == 'detect' else ['open', 'fold'])  # before the arm moved: only open


def test_pick_without_a_grasp_and_with_an_unexpected_error(robot):
    robot.pick_grasp = SimpleNamespace(pick=None, pick_error='too wide')
    outcome, result = run(robot, 'pick_object')
    assert result.failed_stage == 'approach' and 'too wide' in result.message
    robot.fail['pregrasp'] = ValueError('strange')
    outcome, result = run(robot, 'pick_object')
    assert outcome == 'aborted' and 'strange' in result.message and robot.folded
    assert len(robot.errors) == 1 and 'Traceback' in robot.errors[0]


@pytest.mark.parametrize('lost_after, grip, stage', [
    (None, 0.0, 'grasp'), ('lift', 0.27, 'lift'), ('fold', 0.27, 'fold')])
def test_a_lost_object_is_a_failure(robot, lost_after, grip, stage):
    robot.grip, robot.lost_after = grip, lost_after
    if lost_after == 'lift':  # after the closed position is known
        original = robot.pick
        robot.pick = lambda progress, stop: (original(progress, stop),
                                             setattr(robot, 'claw', 0.0))[0]
    outcome, result = run(robot, 'pick_object')
    assert outcome == 'aborted' and result.failed_stage == stage
    assert result.claw_position == pytest.approx(grip) and robot.claw == 0.4
    # What falls while folding is no longer on the table
    assert ('can be repeated' in result.message) == (stage != 'fold')


def test_a_failed_recovery_is_reported(robot):
    robot.fail = {'lift': RosError('bad luck'), 'fold': RosError('arm stuck'),
                  'open': RosError('claw stuck')}
    outcome, result = run(robot, 'pick_object')
    assert outcome == 'aborted' and not result.arm_folded
    for text in ('bad luck', 'arm stuck', 'claw stuck', 'Use prepare_drive'):
        assert text in result.message


def test_pick_does_not_drop_what_the_claw_holds(robot):
    robot.claw = 0.27
    outcome, result = run(robot, 'pick_object')
    assert outcome == 'aborted' and robot.calls == [] and 'open_claw' in result.message


def test_pick_needs_the_docked_robot(robot):
    robot.fail['detect again'] = RosError('The robot is no longer in place at the table: gap')
    outcome, result = run(robot, 'pick_object')
    assert outcome == 'aborted' and 'dock_at_object again' in result.message
    robot.calls.clear()
    robot.arrived = False
    outcome, result = run(robot, 'pick_object')
    assert outcome == 'aborted' and robot.calls == [] and result.arm_folded
    assert result.failed_stage == 'detect' and 'dock_at_object first' in result.message


def test_nothing_moves_after_a_cancel(robot):
    robot.fail['down'] = StopRequested('Stopped')
    outcome, result = run(robot, 'pick_object')
    assert outcome == 'canceled' and robot.calls[-1] == 'down' and not result.arm_folded
    assert 'use prepare_drive before driving' in result.message
    stop = StopToken()
    stop.request()
    robot.calls.clear()
    for name in SKILLS:
        assert run(robot, name, stop=stop)[0] == 'canceled'
    assert robot.calls == []


def test_open_claw_reports_a_dropped_object(robot):
    robot.claw = 0.27
    outcome, result = run(robot, 'open_claw')
    assert outcome == 'succeeded' and result.was_holding
    assert not run(robot, 'open_claw')[1].was_holding
    robot.release = lambda progress, stop: 0.2
    outcome, result = run(robot, 'open_claw')
    assert outcome == 'aborted' and 'did not open' in result.message


def test_busy_and_shutdown(robot):
    server, started = SkillServer(robot, robot), threading.Event()

    def tilt(tilt, stop):
        started.set()
        stop.wait(5.0)

    robot.tilt_kinect = tilt
    outcomes = []
    thread = threading.Thread(target=lambda: outcomes.append(
        run(robot, 'tilt_kinect', server=server, tilt_deg=-45.0)[0]))
    thread.start()
    assert started.wait(2.0)
    outcome, result = run(robot, 'open_claw', server=server)
    assert outcome == 'aborted' and 'tilt_kinect is still running' in result.message
    assert robot.calls == []
    assert server.shutdown(timeout=2.0)
    thread.join()
    assert outcomes == ['canceled']
    assert run(robot, 'open_claw', server=server)[0] == 'aborted'  # nothing new starts


def test_messages_name_skills_instead_of_buttons():
    assert skill_text('x. Press "Reset arm" first') == 'x. Use prepare_drive first'
