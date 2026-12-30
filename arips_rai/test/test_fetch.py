"""Fetching tools against a fake skill server, without the language model.

Needs rai_core: run it with the Python of .venv-rai.
"""

import hashlib
import math
import os
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip('rai')
os.environ.setdefault('ROS_DOMAIN_ID', '42')

import rclpy  # noqa: E402
from ament_index_python.packages import get_package_share_directory  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage  # noqa: E402
from rai.agents.langchain.core import create_react_runnable  # noqa: E402
from rai.communication.ros2 import ROS2Connector  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.task import Future  # noqa: E402

from arips_rai import agent, skills  # noqa: E402
from arips_rai.actions import ActionGroup  # noqa: E402
from arips_rai.fetching import Fetching, language_of  # noqa: E402
from arips_rai.knowledge import KnowledgeBook  # noqa: E402
from arips_rai.locations import LocationBook  # noqa: E402
from arips_rai.navigation import Navigator  # noqa: E402
from arips_rai.object_tools import OBJECT_TOOLS, LookTool  # noqa: E402
from arips_rai.skills import SkillClient  # noqa: E402
from arips_rai.task_memory import TaskMemory  # noqa: E402
from arips_rai.tools import NavigateToLocationTool  # noqa: E402
from arips_rai.vision import Answer, VisionError  # noqa: E402
from fake_nav import FakeNav  # noqa: E402
from fake_skills import FakeSkills  # noqa: E402
from fake_vision import FakeVision  # noqa: E402

OFFICE = (-1.0, 0.5)


class Setup:
    def __init__(self):
        self.fake_node = rclpy.create_node('fake_robot')
        self.nav = FakeNav(self.fake_node)
        self.server = FakeSkills(self.fake_node, self.nav)
        self.executor = MultiThreadedExecutor(6)
        self.executor.add_node(self.fake_node)
        threading.Thread(target=self.executor.spin, daemon=True).start()
        self.connector = ROS2Connector(node_name='arips_rai_test')
        self.book = LocationBook(self.connector.node)
        self.navigator = Navigator(self.connector.node, server_timeout=2.0)
        self.skills = SkillClient(
            self.connector.node, self.navigator.group, server_timeout=2.0, lost_timeout=1.0)
        self.knowledge = KnowledgeBook(
            os.path.join(get_package_share_directory('arips_rai'), 'config', 'knowledge.yaml'))
        wait_until(lambda: self.book.received)

    def fresh(self):
        self.navigator.start_run()
        self.server.duration = 0.02
        self.server.reset()
        self.nav.goals.clear()
        self.nav.drive_time, self.nav.error = 0.05, ''
        self.nav.position, self.nav.yaw = OFFICE, math.pi / 2
        self.memory = TaskMemory()
        self.fetching = Fetching(self.connector, self.book, self.knowledge, self.memory,
                                 self.navigator, self.skills)
        tools = [tool(connector=self.connector, fetching=self.fetching) for tool in OBJECT_TOOLS]
        tools.append(NavigateToLocationTool(connector=self.connector, book=self.book,
                                            navigator=self.navigator, fetching=self.fetching))
        self.tools = {tool.name: tool for tool in tools}
        self.settle()
        self.command('test')

    def command(self, text):
        self.settle()
        self.navigator.start_run()
        self.fetching.start_command(text)

    def settle(self):
        """Wait until the pose of the fake robot has arrived through TF."""
        def arrived():
            pose = self.fetching._robot_pose()
            return pose and math.dist(pose, (*self.nav.position, self.nav.yaw)) < 0.01
        wait_until(arrived)

    def call(self, name, **arguments):
        answer = self.tools[name].invoke(arguments)
        self.settle()
        return answer

    def detect(self, name='green cube'):
        self.call('drive_to_viewpoint', object=name)
        self.call('tilt_kinect', view='table')
        return self.call('detect_object', object=name)

    def pick(self):
        self.detect()
        self.call('dock_at_object')
        return self.call('pick_object')


def wait_until(condition, timeout=5.0):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, 'timeout'
        time.sleep(0.02)


@pytest.fixture(scope='module')
def ros():
    rclpy.init()
    setup = Setup()
    yield setup
    setup.connector.shutdown()
    setup.executor.shutdown()
    rclpy.shutdown()  # the other test files start it again


@pytest.fixture
def setup(ros):
    ros.fresh()
    yield ros
    assert ros.server.violations == []


def test_fetch_and_bring(setup):
    assert 'attempt 1 of 3: green cube found' in setup.detect('Grüner Würfel')
    goal = setup.server.calls[0][2]
    assert (goal.target.point.x, goal.target.point.y) == (-0.30, -0.62)
    assert len(goal.furniture.points) == 4
    assert setup.server.calls[2][2].expected.header.frame_id == 'map'
    assert 'in front of green cube' in setup.call('dock_at_object')
    assert 'holds green cube' in setup.call('pick_object')
    assert setup.memory.held.name == 'green cube'
    assert setup.call('drive_back').startswith('The robot arrived at P1 (office). The claw still')
    assert setup.nav.goals[-1] == pytest.approx((*OFFICE, 90.0), abs=0.01)
    assert 'dropped green cube' in setup.call('open_claw')
    assert setup.server.dropped == [('green cube', pytest.approx(OFFICE))]
    assert setup.memory.held is None


def test_no_drive_if_preparing_fails(setup):
    setup.server.script = {'prepare_drive': ['The arm is blocked.'] * 2}
    assert 'did not drive to hallway: The arm is blocked.' in setup.call(
        'navigate_to_location', location='hallway')
    setup.nav.position = (3.0, 3.0)
    setup.settle()
    assert 'did not drive to P1' in setup.call('drive_back')
    assert setup.nav.goals == []


def test_navigation_prepares_the_drive(setup):
    setup.call('tilt_kinect', view='table')
    assert setup.call('navigate_to_location', location='flur') == (
        'The robot arrived at hallway.')
    assert setup.server.names == ['tilt_kinect', 'prepare_drive']


def test_drive_limit_and_places_reached(setup):
    places = ['hallway', 'office'] * 6
    for place in places:
        assert 'arrived' in setup.call('navigate_to_location', location=place)
    assert f'in this order: {", ".join(places)}.' in setup.fetching.describe_state()
    assert '12 drives are the limit' in setup.call('navigate_to_location', location='hallway')
    assert len(setup.nav.goals) == 12
    setup.command('next')
    assert 'arrived' in setup.call('navigate_to_location', location='hallway')


def test_missing_server_names_the_start_command(setup, monkeypatch):
    monkeypatch.setattr(skills, 'PREFIX', '/nobody_serves_this/')
    setup.fetching._skills = SkillClient(
        setup.connector.node, setup.navigator.group, server_timeout=0.1)
    answer = setup.call('navigate_to_location', location='hallway')
    assert 'ros2 launch object_grasping object_skills.launch.py' in answer
    assert 'ros2 launch arips_gazebo grasping.launch.py skills:=true' in answer
    assert setup.nav.goals == []


def test_order_is_checked(setup):
    assert 'Detect it first' in setup.call('dock_at_object')
    assert 'not docked' in setup.call('pick_object')
    setup.call('drive_to_viewpoint', object='green cube')
    assert 'no attempt used' in setup.call('detect_object', object='green cube')
    assert setup.server.names == ['drive_to_viewpoint']
    setup.call('tilt_kinect', view='table')
    setup.call('detect_object', object='green cube')
    # The drive makes the detection invalid
    setup.call('navigate_to_location', location='hallway')
    assert 'Detect it first' in setup.call('dock_at_object')
    # So does docking for a later docking, and driving away for a pick
    setup.detect()
    setup.call('dock_at_object')
    setup.call('drive_back')
    assert 'not docked' in setup.call('pick_object')


def test_robot_moved_by_somebody_else(setup):
    setup.detect()
    setup.command('next')
    assert setup.fetching._detection
    setup.nav.position = (1.5, 1.5)
    setup.command('next')
    assert 'Detect it first' in setup.call('dock_at_object')


def test_detection_without_table(setup):
    setup.server.script = {'locate_object': ['no table']}
    assert 'no table was found' in setup.detect()
    assert 'did not move' in setup.call('dock_at_object')


def test_detection_limit_and_reset(setup):
    setup.server.script = {'locate_object': ['No object found, 0 hits.'] * 3}
    for i in range(1, 4):
        assert f'attempt {i} of 3: green cube not found: No object' in setup.detect()
    calls = len(setup.server.calls)
    assert 'All 3 detection attempts' in setup.call('detect_object', object='cube')
    assert 'All 3 detection attempts' in setup.call('drive_to_viewpoint', object='cube')
    assert len(setup.server.calls) == calls
    tried = [len(goal.tried) for name, _, goal in setup.server.calls
             if name == 'drive_to_viewpoint']
    assert tried == [0, 1, 2]
    setup.command('again')
    assert 'attempt 1 of 3: green cube found' in setup.detect()


def test_no_other_viewpoint(setup):
    for _ in range(3):
        setup.call('drive_to_viewpoint', object='green cube')
    assert 'no viewpoint was found' in setup.call('drive_to_viewpoint', object='green cube')


def test_pick_limit(setup):
    setup.server.script = {'pick_object': ['The claw closed on nothing.'] * 3}
    assert 'attempt 1 of 3 failed at the stage "grasp"' in setup.pick()
    assert 'can be repeated' in setup.call('pick_object')
    assert 'No attempts are left' in setup.call('pick_object')
    assert 'all 3 pick attempts' in setup.call('pick_object')
    assert setup.server.names.count('pick_object') == 3
    assert setup.memory.held is None


def test_no_second_pick_if_the_object_is_gone(setup):
    setup.detect()
    setup.call('dock_at_object')
    setup.server.script = {'pick_object': ['The object was lost while folding the arm']}
    assert 'drive_to_viewpoint, detect_object' in setup.call('pick_object')
    assert 'Nothing done: the robot is not docked' in setup.call('pick_object')
    assert setup.memory.command.picks == 1


@pytest.mark.parametrize('text, language', [
    ('Bring mir den Schraubenzieher', 'German'), ('Büro', 'German'), ('fahr zum Tisch', 'German'),
    ('Bring me the green cube from the table', 'English'), ('Office, please', 'English'),
    ('Vai in cucina', '')])
def test_language(text, language):
    assert language == language_of(text)


def test_docked_with_a_gap(setup):
    setup.server.script = {'dock_at_object': ['gap']}
    setup.detect()
    assert 'gap to the table' in setup.call('dock_at_object')
    assert 'holds green cube' in setup.call('pick_object')


@pytest.mark.parametrize('skill', ['prepare_drive', 'open_claw'])
def test_object_lost(setup, skill):
    setup.pick()
    setup.server.script = {skill: ['lost']}
    answers = setup.call('drive_back') + setup.call('open_claw')
    assert 'lost' in answers and 'has dropped' not in answers
    assert setup.memory.held is None


def test_object_lost_during_the_drive(setup):
    setup.pick()
    setup.server.script = {'prepare_drive': ['', 'lost']}
    answer = setup.call('drive_back')
    assert 'arrived at P1 (office).' in answer and 'green cube was lost on the way' in answer
    assert 'Call drive_back' not in answer  # it is there already
    assert setup.memory.held is None


def test_object_lost_on_the_way_elsewhere(setup):
    setup.pick()
    setup.server.script = {'prepare_drive': ['', 'lost']}
    answer = setup.call('navigate_to_location', location='hallway')
    assert 'was lost on the way' in answer and 'Call drive_back now' in answer


def test_one_object_at_a_time(setup):
    setup.pick()
    for name, arguments in [('drive_to_viewpoint', {'object': 'screwdriver'}),
                            ('dock_at_object', {}), ('pick_object', {})]:
        assert 'holds green cube' in setup.call(name, **arguments)


def test_unknown_object(setup):
    assert "it is not known where 'tape' is" in setup.call('drive_to_viewpoint', object='tape')
    assert 'no furniture is known' in setup.call(
        'drive_to_viewpoint', object='tape', place='shelf')
    assert setup.server.calls == []
    setup.server.reset(objects=['tape'])
    setup.call('drive_to_viewpoint', object='tape', place='Tisch')
    goal = setup.server.calls[0][2]
    assert (goal.target.point.x, goal.target.point.y) == pytest.approx((-0.075, -1.024))
    setup.call('tilt_kinect', view='table')
    assert 'tape found' in setup.call('detect_object', object='tape')
    assert setup.server.calls[-1][2].prompt == 'tape'
    assert setup.server.calls[-1][2].expected.header.frame_id == ''


def test_late_cancel_does_not_hit_the_next_command(setup):
    for _ in range(10):
        setup.navigator.stop()
        setup.navigator.start_run()
        assert 'open' in setup.tools['open_claw'].invoke({})
        assert setup.server.canceled == 0


def test_drive_back_across_commands(setup):
    setup.pick()
    setup.command('drive to the hallway')
    setup.call('navigate_to_location', location='hallway')
    setup.command('drop it and drive back')
    setup.call('open_claw')
    answer = setup.call('drive_back', place='P3')
    assert 'did not move' in answer and 'P2: at the table' in answer
    assert 'no single saved place' in setup.call('drive_back', place='P9')
    # The robot has not driven in this command: back to where it was before
    assert 'without a place goes to P2' in setup.fetching.describe_state()
    assert setup.call('drive_back').startswith('The robot arrived at P2 (at the table).')
    assert setup.nav.position == pytest.approx((-0.7, -0.62))
    assert 'P1 (office)' in setup.call('drive_back', place='office')


def test_giving_up_returns_to_the_start_only(setup):
    setup.call('navigate_to_location', location='hallway')
    setup.command('fetch')
    setup.call('drive_to_viewpoint', object='green cube')
    assert 'P2 (hallway)' in setup.call('drive_back')
    assert 'did not move' in setup.call('drive_back')
    assert setup.nav.position == pytest.approx((-0.5, 3.0))


@pytest.mark.parametrize('delay', [0.0, 0.4])
@pytest.mark.parametrize('name, skill', [
    ('drive_to_viewpoint', 'drive_to_viewpoint'), ('tilt_kinect', 'tilt_kinect'),
    ('detect_object', 'locate_object'), ('dock_at_object', 'dock_at_object'),
    ('pick_object', 'pick_object'), ('drive_back', 'prepare_drive'), ('open_claw', 'open_claw')])
def test_stop_during_every_skill(setup, name, skill, delay):
    arguments = {'drive_to_viewpoint': {'object': 'green cube'}, 'tilt_kinect': {'view': 'table'},
                 'detect_object': {'object': 'green cube'}}
    if name in ('detect_object', 'dock_at_object', 'drive_back', 'pick_object'):
        setup.detect()
    if name == 'pick_object':
        setup.call('dock_at_object')
    calls = len(setup.server.calls)
    setup.server.duration = 5.0
    start = time.monotonic()
    threading.Timer(delay, setup.navigator.stop).start()
    assert 'the user stopped the robot' in setup.call(name, **arguments.get(name, {}))
    assert time.monotonic() - start < 3.0
    # Nothing else runs until the next command
    setup.server.duration = 0.02
    assert 'the user stopped' in setup.call('open_claw')
    assert 'the user stopped' in setup.call('navigate_to_location', location='hallway')
    assert len(setup.server.calls) == calls and setup.nav.goals == []
    setup.command('next')
    assert 'arrived' in setup.call('navigate_to_location', location='hallway')
    assert setup.server.folded


def test_object_in_the_claw_after_a_stopped_pick(setup):
    """Cancelled after closing the claw: only the next prepare_drive tells."""
    setup.server.held = 'green cube'
    setup.call('navigate_to_location', location='hallway')
    assert 'unknown object' in setup.memory.describe()
    assert 'still holds an unknown object' in setup.call(
        'drive_to_viewpoint', object='screwdriver')


def test_search_after_a_stopped_pick(setup):
    """The object may be in the claw. Without asking, the robot would search for it on the table."""
    setup.detect()
    setup.call('dock_at_object')
    setup.server.duration = 5.0
    threading.Timer(0.3, setup.navigator.stop).start()
    assert 'not known whether the claw holds green cube' in setup.call('pick_object')
    setup.server.duration = 0.02
    setup.server.held = 'green cube'    # stopped after closing the claw
    setup.command('bring me the green cube')
    calls = len(setup.server.calls)
    assert 'the claw still holds green cube' in setup.call(
        'drive_to_viewpoint', object='green cube')
    assert setup.server.names[calls:] == ['prepare_drive']
    assert setup.server.folded
    # Nothing in the claw: the search goes on as usual, and nothing is asked twice
    setup.call('open_claw')
    setup.fetching._stopped_pick = 'green cube'
    for _ in range(2):
        assert 'stands at viewpoint' in setup.call('drive_to_viewpoint', object='green cube')
    assert setup.server.names[calls:].count('prepare_drive') == 2


def test_arriving_with_an_object(setup):
    setup.command('take the cube to the hallway')
    setup.pick()
    answer = setup.call('navigate_to_location', location='hallway')
    assert 'still holds green cube' in answer and '"take the cube to the hallway"' in answer
    assert 'still holds green cube' in setup.call('drive_back')


def test_dropped_object_lies_on_the_robot(setup):
    setup.pick()
    answer = setup.call('open_claw')
    assert 'at the table' in answer and 'lies on top of the robot' in answer
    # It is not where it was dropped after a drive
    assert 'still lies on top of the robot' in setup.call('drive_back')
    setup.command('next')
    assert 'on top' not in setup.call('navigate_to_location', location='hallway')


def test_busy_server_uses_no_attempt(setup):
    setup.detect()
    setup.server._running.acquire()
    try:
        assert 'no attempt used: Busy' in setup.call('detect_object', object='green cube')
    finally:
        setup.server._running.release()
    assert setup.memory.command.detections == 1
    assert 'stands at the table' in setup.call('dock_at_object')


def test_server_texts_use_the_names_of_the_tools():
    text = skills.tool_text('Use locate_object and dock_at_object again.')
    assert text == 'Use detect_object and dock_at_object again'
    for text in ['The arm is not folded, use prepare_drive before driving', 'x. Use prepare_drive '
                 'before anything else', 'Use prepare_drive first', 'tilt it to about -45 deg']:
        assert 'prepare_drive' not in skills.tool_text(text) and '45' not in skills.tool_text(text)


def test_lost_server(ros):
    """The reason stays the lost server, it is not reported as a stop by the user."""
    ros.fresh()
    node = rclpy.create_node('fake_dying')
    executor = MultiThreadedExecutor(2)
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    ros.server.close()
    server = FakeSkills(node, ros.nav)
    try:
        server.duration = 6.0
        ros.skills = SkillClient(ros.connector.node, ros.navigator.group, lost_timeout=1.0)
        ros.fetching._skills = ros.skills
        threading.Timer(1.0, server.close).start()
        assert 'connection to the object skill server was lost' in ros.call('open_claw')
        assert 'connection to the object skill server was lost' in ros.call(
            'navigate_to_location', location='hallway')
    finally:
        executor.shutdown(timeout_sec=0.1)
        ros.server = FakeSkills(ros.fake_node, ros.nav)
        ros.skills = SkillClient(
            ros.connector.node, ros.navigator.group, server_timeout=2.0, lost_timeout=1.0)
    ros.fresh()
    assert 'arrived' in ros.call('navigate_to_location', location='hallway')


def test_lost_answers(setup):
    """The server is there, but its answer to the goal or its result after a stop never comes."""
    group = ActionGroup()
    action = SkillClient(setup.connector.node, group, answer_timeout=0.5)._actions['open_claw']
    assert action._client.wait_for_server(timeout_sec=5.0)
    start = time.monotonic()
    assert not action._wait(Future(), answer=True)
    threading.Timer(1.0, lambda: setattr(group, '_stop_reason', 'stop')).start()
    assert not action._wait(Future())
    assert 1.9 < time.monotonic() - start < 4.0


@pytest.fixture
def see(setup):
    def use(**answers):
        fake = FakeVision(setup.server, **answers)
        setup.fetching._vision = fake
        setup.tools['look'] = LookTool(connector=setup.connector, fetching=setup.fetching)
        return fake
    return use


def test_images_confirm(setup, see):
    vision = see()
    assert 'camera image confirms that it is green cube' in setup.detect()
    setup.call('dock_at_object')
    assert 'wrist camera agrees: A green cube is held.' in setup.call('pick_object')
    setup.call('drive_back')
    answer = setup.call('open_claw')
    assert 'dropped green cube' in answer and 'camera' not in answer
    assert vision.asked == [('outlined', 'green cube', '')] + [
        ('in_claw', 'green cube', 'green cube')] * 2


def test_images_disagree_but_do_not_steer(setup, see):
    no = Answer('no', 'A shoe.')
    see(outlined=no, in_claw=no)
    answer = setup.detect()
    assert 'green cube found' in answer and 'does not look like green cube: A shoe.' in answer
    assert 'in front of green cube' in setup.call('dock_at_object')
    answer = setup.call('pick_object')
    assert 'claw holds green cube now' in answer and 'claw seems to be empty: A shoe.' in answer
    assert setup.memory.held.name == 'green cube'
    answer = setup.call('open_claw')
    assert 'dropped green cube' in answer and 'claw seemed to be empty' in answer


@pytest.mark.parametrize('verdict, text', [
    ('yes', 'But the camera image seems to show it: On the floor. Try another viewpoint.'),
    ('no', 'does not seem to show it either: On the floor. Try another viewpoint.'),
    ('unclear', '0 hits. Try another viewpoint.')])
def test_image_when_nothing_is_found(setup, see, verdict, text):
    vision = see(visible=Answer(verdict, 'On the floor.'))
    setup.server.script = {'locate_object': ['No object found, 0 hits.']}
    assert setup.detect('screwdriver').endswith(text)
    assert vision.asked == [('visible', 'red black screwdriver', '')]


@pytest.mark.parametrize('verdict, text', [
    ('yes', 'seems to be visible in the image of the wrist camera: On the robot.'),
    ('no', 'may lie on the robot. The image of the wrist camera does not show it.'),
    ('unclear', 'not known where it is, it may lie on the robot.')])
@pytest.mark.parametrize('skill, replies', [('prepare_drive', ('', 'lost')),
                                            ('open_claw', ('lost',))])
def test_image_of_a_lost_object(setup, see, skill, replies, verdict, text):
    see(lost=Answer(verdict, 'On the robot.'))
    setup.pick()
    setup.server.script = {skill: list(replies)}
    answer = setup.call('drive_back') + setup.call('open_claw')
    assert 'was lost on the' in answer and text in answer
    assert setup.memory.held is None


def test_failing_vision_changes_nothing(setup, see):
    texts = []
    for use in (False, True):
        setup.fresh()
        if use:
            vision = see(outlined=VisionError('timeout'), look=VisionError('timeout'))
        texts.append([setup.pick(), setup.call('drive_back'), setup.call('open_claw')])
    assert texts[0] == texts[1]
    assert len(vision.asked) == 1   # not tried again in this command
    assert setup.call('look', camera='wrist', question='?') == 'No answer: timeout.'


def test_only_reliable_checks_run_on_their_own(setup, see):
    vision = see()
    vision.automatic = {'in_claw'}
    setup.pick()
    assert [name for name, *_ in vision.asked] == ['in_claw']


def test_look(setup, see):
    see(look=Answer('', 'A table with a cube.'))
    setup.call('tilt_kinect', view='down')
    assert setup.call('look', camera='kinect', question='What is there?') == (
        'In the image of the kinect camera: A table with a cube. The Kinect looks straight down '
        'at the robot and the floor before it.')
    see(look=Answer('no', 'It is empty.'))
    assert setup.call('look', camera='wrist', question='Is it held?') == (
        'In the image of the wrist camera: Answer: no. It is empty.')
    setup.navigator.stop()
    assert 'the user stopped' in setup.call('look', camera='wrist', question='?')


def test_prompt_mentions_look_only_with_vision():
    assert 'look' not in agent.object_prompt()
    assert 'use look' in agent.object_prompt(vision=True)


class StubModel:
    """Requests one tool call, then answers. Keeps the system prompts."""

    def __init__(self):
        self.prompts = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages, config=None):
        assert [type(m) for m in messages].count(SystemMessage) == 1
        self.prompts.append(messages[0].content)
        if len(self.prompts) == 1:
            return AIMessage('', tool_calls=[
                {'name': 'open_claw', 'args': {}, 'id': '1'}])
        return AIMessage('done')


def test_memory_is_fresh_in_every_request(setup):
    setup.pick()
    model = StubModel()
    memory = setup.memory

    def prompt():
        return 'State: ' + memory.describe()
    graph = create_react_runnable(
        llm=agent.CurrentPromptModel(model, prompt), tools=list(setup.tools.values()))
    messages = [HumanMessage('stay'), AIMessage('ok'), HumanMessage('go')]
    setup.nav.position = (3.0, 3.0)
    setup.settle()
    agent.AripsAgent(graph, prompt, setup.navigator, setup.fetching).invoke(
        {'messages': messages})
    first, second = model.prompts
    assert 'start of the command "go"' in first
    assert 'In the claw: green cube' in first and 'In the claw: nothing' in second
    assert messages[-1].content == 'done'
    # Failures of earlier commands count for nothing until the first tool call
    assert agent.NEW_COMMAND in first and agent.NEW_COMMAND not in second


def test_dropping_an_object_drops_the_history(setup):
    def run(*texts):
        messages = [SystemMessage('s')] + [HumanMessage(text) for text in texts]
        graph = SimpleNamespace(invoke=lambda *args, **kwargs: None)
        agent.AripsAgent(graph, lambda: 's', setup.navigator, setup.fetching).invoke(
            {'messages': messages})
        return len(messages)
    assert run('first', 'second') == 3
    setup.pick()
    setup.call('open_claw')
    assert run('first', 'second') == 2
    assert run('first', 'second') == 3


def test_trim_by_size():
    def history():
        return [SystemMessage('s')] + [HumanMessage('x' * 100) for _ in range(5)]
    messages = history()
    agent.trim_history(messages, 8, 250)
    assert len(messages) == 3 and isinstance(messages[0], SystemMessage)
    messages = history()
    agent.trim_history(messages, 8, 10)
    assert len(messages) == 2
    messages = history()
    agent.trim_history(messages, 3)
    assert len(messages) == 4


def test_new_language_drops_the_history():
    german, english = HumanMessage('Bring mir den Würfel'), HumanMessage('Go to the office')
    assert agent.language_changed([german, AIMessage('Gut'), english])
    assert not agent.language_changed([german, AIMessage('Gut'), HumanMessage('ok')])
    assert not agent.language_changed([english])


def test_navigation_only_mode_is_unchanged(ros, monkeypatch):
    digest = hashlib.sha256(agent.SYSTEM_PROMPT.encode()).hexdigest()
    assert digest == (
        '1fc0f8d3bddb52d822bbf94ec19bedc5777d223a6b5525d5cc06bf01835fea4e')
    seen = {}

    def create(llm, tools):
        seen.update(llm=llm, tools=[tool.name for tool in tools], drive=tools[2])
    monkeypatch.setattr(agent, 'create_react_runnable', create)
    monkeypatch.setattr(agent, 'get_llm_model', lambda *args, **kwargs: 'model')
    node = rclpy.create_node('navigation_only')
    connector = SimpleNamespace(node=node)
    monkeypatch.setattr(agent, 'ListLocationsTool', lambda **k: SimpleNamespace(name='list'))
    monkeypatch.setattr(agent, 'GetRobotLocationTool', lambda **k: SimpleNamespace(name='where'))
    monkeypatch.setattr(
        agent, 'NavigateToLocationTool', lambda **k: SimpleNamespace(name='drive', **k))
    created = agent.create_agent(connector, object_skills=False)
    assert seen['llm'] == 'model' and seen['tools'] == ['list', 'where', 'drive']
    assert seen['drive'].fetching is None and created.fetching is None
