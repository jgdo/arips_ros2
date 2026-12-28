"""Location lookup and the navigation tool against a fake action server.

Needs no language model, but rai_core: run it with the Python of .venv-rai.
"""

import os
import threading
import time

import pytest

pytest.importorskip('rai')
os.environ.setdefault('ROS_DOMAIN_ID', '42')

import rclpy  # noqa: E402
from arips_semantic_map_msgs.msg import Location, SemanticMap  # noqa: E402
from rai.communication.ros2 import ROS2Connector  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402

from arips_rai.locations import LocationBook  # noqa: E402
from arips_rai.navigation import Navigator  # noqa: E402
from arips_rai.tools import (  # noqa: E402
    GetRobotLocationTool, ListLocationsTool, NavigateToLocationTool)
from fake_nav import FakeNav  # noqa: E402


class Setup:
    def __init__(self):
        self.nav_node = rclpy.create_node('fake_nav')
        self.nav = FakeNav(self.nav_node)
        self.executor = MultiThreadedExecutor(4)
        self.executor.add_node(self.nav_node)
        threading.Thread(target=self.executor.spin, daemon=True).start()
        self.connector = ROS2Connector(node_name='arips_rai_test')
        self.book = LocationBook(self.connector.node)
        self.navigator = Navigator(self.connector.node)
        tool = {'connector': self.connector, 'book': self.book}
        self.drive = NavigateToLocationTool(**tool, navigator=self.navigator)
        self.where = GetRobotLocationTool(**tool)
        self.list = ListLocationsTool(**tool)
        wait_until(lambda: self.book.received)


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


@pytest.fixture
def setup(ros):
    ros.nav.goals.clear()
    ros.nav.canceled = 0
    ros.nav.error = ''
    ros.nav.drive_time = 0.2
    ros.navigator.start_run()
    return ros


def test_every_alias_drives_to_the_same_pose(setup):
    for name in ['office', 'büro', 'BÜRO', ' Buero ']:
        assert setup.drive.invoke({'location': name}) == 'The robot arrived at office.'
    assert len(setup.nav.goals) == 4
    for goal in setup.nav.goals:
        assert goal == pytest.approx((-1.0, 0.5, 90.0))


def test_unknown_location_does_not_drive(setup):
    answer = setup.drive.invoke({'location': 'garage'})
    assert 'did not move' in answer and 'hallway (also: flur)' in answer
    assert setup.nav.goals == []


def test_failure_reason_is_reported(setup):
    setup.nav.error = 'door is locked'
    answer = setup.drive.invoke({'location': 'hallway'})
    assert answer == (
        'The robot did not reach hallway: the navigation failed: door is locked.')


@pytest.mark.parametrize('delay', [0.0, 0.5])
def test_stop_cancels_and_blocks_further_drives(setup, delay):
    setup.nav.drive_time = 5.0
    start = time.monotonic()
    threading.Timer(delay, setup.navigator.stop).start()
    answer = setup.drive.invoke({'location': 'hallway'})
    assert 'the user stopped the robot' in answer
    assert time.monotonic() - start < 3.0
    assert len(setup.nav.goals) == setup.nav.canceled

    goals = len(setup.nav.goals)
    assert 'stopped' in setup.drive.invoke({'location': 'office'})
    assert len(setup.nav.goals) == goals

    setup.nav.drive_time = 0.1
    setup.navigator.start_run()
    assert 'arrived' in setup.drive.invoke({'location': 'office'})


def test_robot_location(setup):
    setup.drive.invoke({'location': 'hallway'})
    wait_until(lambda: setup.where.invoke({}) == 'The robot is at hallway.')


def test_map_updates_apply_at_once(setup):
    book = LocationBook(setup.nav_node)
    assert 'No semantic map' in book.describe()
    book.update(SemanticMap())
    assert 'no named locations' in book.describe()
    book.update(SemanticMap(locations=[Location(names=['lab'])]))
    assert book.find('LAB').names[0] == 'lab'


def test_empty_list_is_explicit(ros):
    book = LocationBook(ros.connector.node)
    book._map = None
    assert book.describe().startswith('Known locations: []\nNo semantic map received')
    book.update(SemanticMap())
    assert book.describe() == 'Known locations: []\nThe semantic map has no named locations.'
