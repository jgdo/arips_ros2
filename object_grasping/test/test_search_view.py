import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from builtin_interfaces.msg import Time
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from std_msgs.msg import Header

from object_grasping import ros_interface
from object_grasping.pipeline import GraspPipeline
from object_grasping.ros_interface import GraspNode, RosError, StopRequested, StopToken
from object_grasping.ui import MainWindow

TARGET = -0.785


class Kinect:
    """Run the real tilt method against a simulated joint and camera at 100 Hz."""

    tilt_kinect = GraspNode.tilt_kinect

    def __init__(self, monkeypatch, speed=3.0, end=0.0, joint_states=True, images=True):
        self.p = {
            'kinect_command_topic': '/tilt', 'kinect_joint': 'kinect_joint',
            'kinect_image_topic': '/image', 'tilt_tolerance': 0.03,
            'tilt_timeout_s': 1.0, 'kinect_timeout_s': 0.2,
        }.__getitem__
        monkeypatch.setattr(ros_interface, 'decode_compressed', lambda msg: msg.data)
        self.kinect = ros_interface._LatestCompressed()
        self.kinect_pub = SimpleNamespace(
            get_subscription_count=lambda: 1, publish=self._command)
        self.commands = []
        self._goal = self._position = -1.05
        self._speed, self._end = speed, end
        self._joint_states, self._images = joint_states, images
        self._kinect_tilt = (None, 0.0, None)
        self._running = True
        self._thread = threading.Thread(target=self._simulate, daemon=True)
        self._thread.start()

    def _command(self, msg):
        self.commands.append(msg.data[0])
        self._goal = min(msg.data[0], self._end)  # the joint blocks at end

    def _simulate(self):
        tick = 0
        while self._running:
            tick += 1
            step = self._speed * 0.01
            self._position += float(np.clip(self._goal - self._position, -step, step))
            stamp = Time(sec=tick)
            if self._joint_states:
                self._kinect_tilt = (self._position, time.monotonic(), stamp)
            if self._images:
                # Images arrive 5 ticks after they were taken
                taken = Time(sec=max(0, tick - 5))
                self.kinect.put(SimpleNamespace(data=tick - 5, header=Header(stamp=taken)))
            time.sleep(0.01)

    def close(self):
        self._running = False
        self._thread.join()


@pytest.fixture
def make_kinect(monkeypatch):
    created = []

    def make(**kwargs):
        created.append(Kinect(monkeypatch, **kwargs))
        return created[-1]

    yield make
    for kinect in created:
        kinect.close()


def test_tilt_waits_for_a_still_joint_and_an_image_taken_afterwards(make_kinect):
    kinect = make_kinect(speed=1.0)
    begin = time.monotonic()
    assert kinect.tilt_kinect(TARGET) == pytest.approx(TARGET, abs=0.003)
    assert time.monotonic() - begin > 0.5  # 0.26 s of motion and 0.3 s of standing still
    assert kinect.commands == [TARGET]
    arrived = kinect._kinect_tilt[2].sec
    # The newest image is from after the arrival although images are delivered late
    assert kinect.kinect.latest().image > arrived - 30


@pytest.mark.parametrize('kwargs, error', [
    ({'end': -0.9}, 'did not reach -45 deg, kinect_joint is at -5'),
    ({'joint_states': False}, 'No kinect_joint position'),
    ({'images': False}, 'No image on /image after tilting'),
])
def test_tilt_fails_when_not_confirmed(make_kinect, kwargs, error):
    with pytest.raises(RosError, match=error):
        make_kinect(**kwargs).tilt_kinect(TARGET)


def test_images_are_compared_by_the_time_they_were_taken(monkeypatch):
    monkeypatch.setattr(ros_interface, 'decode_compressed', lambda msg: msg.data)
    camera = ros_interface._LatestCompressed()
    camera.put(SimpleNamespace(data='old', header=Header(stamp=Time(sec=4))))
    assert camera.wait_taken_after(Time(sec=5), 0.05) is None
    camera.put(SimpleNamespace(data='new', header=Header(stamp=Time(sec=5, nanosec=1))))
    assert camera.wait_taken_after(Time(sec=5), 0.05).image == 'new'


def test_stop_holds_the_measured_tilt(make_kinect):
    kinect = make_kinect(speed=0.2)
    stop = StopToken()
    timer = threading.Timer(0.2, stop.request)
    timer.start()
    with pytest.raises(StopRequested, match='^Stopped$'):
        kinect.tilt_kinect(TARGET, stop=stop)
    assert kinect.commands[0] == TARGET and len(kinect.commands) == 2
    assert -1.05 < kinect.commands[1] < -0.9


def test_search_view_button_returns_to_live_view(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    frame = SimpleNamespace(seq=7, latest=lambda: SimpleNamespace(image=image))
    tilts = []

    def tilt_kinect(tilt, stop):
        tilts.append(tilt)
        return tilt

    params = {'grasp_model': 'shape_contours', 'search_tilt': -np.pi / 4}
    node = SimpleNamespace(p=params.__getitem__, kinect=frame, wrist=frame,
                           tilt_kinect=tilt_kinect)
    window = MainWindow(node, GraspPipeline(node))

    def wait_until_idle():
        for _ in range(200):
            if not window.worker.busy:
                return
            QTest.qWait(10)
        assert not window.worker.busy

    try:
        wait_until_idle()
        window.frozen = True
        window.move_button.setEnabled(True)
        window.search_button.click()
        wait_until_idle()
        assert tilts == [-np.pi / 4]
        assert not window.frozen and not window.move_button.isEnabled()
        assert window.status.text() == 'Kinect tilted to -45 deg | Live view'
        assert not window.stop_button.isEnabled()
    finally:
        window.close()
        app.processEvents()
