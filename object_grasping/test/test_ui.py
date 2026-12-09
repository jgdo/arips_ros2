import threading
from types import SimpleNamespace

import numpy as np
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from object_grasping.pipeline import GraspResult
from object_grasping.ui import MainWindow


def _wait_for(predicate):
    for _ in range(200):
        if predicate():
            return
        QTest.qWait(10)
    assert predicate()


def test_automatic_pick_displays_results_while_running_and_can_stop(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    mask = np.ones((32, 32), dtype=bool)
    crop = (0, 0, 32, 32)
    point = np.zeros(3)
    detection = SimpleNamespace(
        image=image, masks=[mask], crop=crop, selected=0, scores=[0.8], targets=None)
    correspondence = SimpleNamespace(mask=mask, visibility=0.9)
    grasp = SimpleNamespace(
        on_mask=True, center=(16, 16), angle=0, opening=6, jaw=6, score=0.9, crop=crop,
        corners=np.array([[13, 13], [13, 19], [19, 19], [19, 13]]))
    pick = SimpleNamespace(position=point, yaw=0, near_center=True, num_points=100)
    frame = SimpleNamespace(seq=7, latest=lambda: SimpleNamespace(image=image))
    pipeline = SimpleNamespace(
        load_models=lambda progress: None, grasp_model='grconvnet_cornell',
        detection=None, wrist=None, pick_pose=None)
    continue_to_match = threading.Event()
    continue_to_grasp = threading.Event()

    def detect_and_pick(image, crop, prompt, progress, stage, stop):
        pipeline.detection = detection
        stage('detection', detection)
        while not continue_to_match.is_set():
            stop.wait(0.01)
        stage('correspondence', GraspResult(image, correspondence))
        while not continue_to_grasp.is_set():
            stop.wait(0.01)
        pipeline.wrist, pipeline.pick_pose = correspondence, pick
        stage('grasp', GraspResult(image, correspondence, grasp, pick))
        progress('Moving down ...')
        stop.wait(3.0)
        raise AssertionError('The UI did not send Stop to the worker')

    pipeline.detect_and_pick = detect_and_pick
    window = MainWindow(SimpleNamespace(kinect=frame, wrist=frame), pipeline)
    try:
        _wait_for(lambda: not window.worker.busy)
        window.prompt.setText('tape')
        window.detect_and_pick_button.click()
        _wait_for(lambda: window.status.text().startswith('1 instance'))
        assert window.kinect_view._image[16, 16, 1] > 0
        assert not window.wrist_frozen
        assert window.stop_button.isEnabled() and window.worker.busy

        continue_to_match.set()
        _wait_for(lambda: window.wrist_frozen)
        assert window.wrist_view._image[16, 16, 1] > 0
        assert not window.pick_button.isEnabled()

        continue_to_grasp.set()
        _wait_for(lambda: window.status.text() == 'Moving down ...')
        assert 'pick (0.000, 0.000, 0.000)' in window.wrist_view.text
        np.testing.assert_array_equal(window.wrist_view._image[16, 16], [255, 0, 0])
        assert window.worker.busy

        window.stop_button.click()
        _wait_for(lambda: not window.worker.busy)
        assert window.status.text() == 'Stopped'
        assert window.wrist_frozen
        assert pipeline.wrist is None and pipeline.pick_pose is None
        assert not window.stop_button.isEnabled() and not window.pick_button.isEnabled()
        assert window.detect_and_pick_button.isEnabled()
    finally:
        window.worker.request_stop()
        _wait_for(lambda: not window.worker.busy)
        window.close()
        app.processEvents()
