"""KinectPause with fake costmap services."""

import threading
import time

import pytest
import rclpy
from arips_actions.kinect_pause import KinectPause
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from std_srvs.srv import SetBool

NAMES = ['/kinect_pause_test/local', '/kinect_pause_test/global']


class Costmaps:
    """Two services that record every request."""

    def __init__(self, node, names):
        self.calls = {name: [] for name in names}
        self.reject = 0  # Number of requests to switch on that fail.
        self.services = [
            node.create_service(SetBool, name, lambda req, res, name=name: self.on(name, req, res))
            for name in names]

    def on(self, name, request, response):
        response.success = not (request.data and self.reject > 0)
        if request.data:
            self.reject -= 1
        self.calls[name].append(request.data)
        return response


@pytest.fixture
def setup():
    rclpy.init()
    executor = MultiThreadedExecutor(4)

    def make(names=NAMES, served=NAMES):
        server = rclpy.create_node('kinect_pause_test_server')
        client = rclpy.create_node('kinect_pause_test_client', parameter_overrides=[
            Parameter('kinect_toggle_services', Parameter.Type.STRING_ARRAY, names)])
        costmaps, pause = Costmaps(server, served), KinectPause(client)
        executor.add_node(server)
        executor.add_node(client)
        threading.Thread(target=executor.spin, daemon=True).start()
        for c in pause._clients:
            if c.srv_name in served:
                assert c.wait_for_service(10.0)
        return costmaps, pause
    yield make
    executor.shutdown()
    rclpy.shutdown()


def test_off_while_running(setup):
    costmaps, pause = setup()

    def action(goal):
        assert all(calls == [False] for calls in costmaps.calls.values())
        return goal + 1
    assert pause.wrap(action)(1) == 2
    assert all(calls == [False, True] for calls in costmaps.calls.values())


def test_on_after_exception(setup):
    costmaps, pause = setup()

    def action(_):
        raise ValueError
    with pytest.raises(ValueError):
        pause.wrap(action)(None)
    assert all(calls == [False, True] for calls in costmaps.calls.values())


def test_overlapping_goals(setup):
    costmaps, pause = setup()
    release = threading.Event()
    first = threading.Thread(target=pause.wrap(lambda _: release.wait(5)), args=(None,))
    first.start()
    while not all(costmaps.calls.values()):
        time.sleep(0.01)
    pause.wrap(lambda _: None)(None)  # Rejected while the first one runs.
    assert all(calls == [False] for calls in costmaps.calls.values())
    release.set()
    first.join()
    assert all(calls == [False, True] for calls in costmaps.calls.values())


def test_switching_on_is_repeated(setup):
    costmaps, pause = setup(NAMES[:1], NAMES[:1])
    costmaps.reject = 1
    pause.wrap(lambda _: None)(None)
    assert costmaps.calls[NAMES[0]] == [False, True, True]


@pytest.mark.parametrize('served', [NAMES[:1], []])
def test_missing_service(setup, served):
    costmaps, pause = setup(NAMES, served)
    start = time.monotonic()
    assert pause.wrap(lambda _: 'done')(None) == 'done'
    assert time.monotonic() - start < 0.5
    assert all(calls == [False, True] for calls in costmaps.calls.values())


def test_disabled(setup):
    _, pause = setup([''], [])
    assert not pause._clients
    assert pause.wrap(lambda _: 'done')(None) == 'done'
