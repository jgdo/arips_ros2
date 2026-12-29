import threading
from types import SimpleNamespace

import numpy as np
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from object_grasping.pipeline import GraspPipeline, GraspResult, WristView
from object_grasping.shape_grasp import detect_shape_grasp
from object_grasping.ui import MainWindow, draw_shape_result


def _wait_for(predicate):
    for _ in range(200):
        if predicate():
            return
        QTest.qWait(10)
    assert predicate()


def test_center_weight_updates_the_frozen_shape_and_published_pick_pose(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    frame = SimpleNamespace(seq=7, latest=lambda: SimpleNamespace(image=image))
    correspondence = SimpleNamespace(mask=np.ones(image.shape[:2], dtype=bool), visibility=0.9)
    published = []
    params = {'grasp_model': 'shape_contours', 'shape_center_weight': 0.1}
    node = SimpleNamespace(
        p=params.__getitem__, kinect=frame, wrist=frame,
        publish_pick=lambda position, yaw: published.append((position, yaw)),
        current_arm_joints=lambda: {'joint_2': 0.0},
        tool_pose=lambda position, yaw: position,
        # The larger slab is closer to the mass centre but costs more joint movement.
        compute_ik_branches=lambda position: {1: {'joint_2': np.pi / 2 if position[1] < 0 else 0}},
    )
    x, y = np.meshgrid(np.linspace(-0.03, 0.03, 241),
                       np.r_[np.linspace(-0.037, -0.013, 97), np.linspace(0.016, 0.028, 49)])
    points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 0.2)))
    pipeline = GraspPipeline(node)
    window = MainWindow(node, pipeline)
    try:
        _wait_for(lambda: not window.worker.busy)
        assert window.center_weight.value() == 0.1
        pipeline.wrist = WristView(
            image, correspondence, points, (np.eye(3), np.zeros(3)), np.eye(3),
            tool_pose=(np.eye(3), np.zeros(3)), points_object_base=points, points_tool=points)
        window.worker.run('grasp', pipeline.detect_grasp)
        _wait_for(lambda: not window.worker.busy)
        assert window.pick_button.isEnabled() and window.wrist_frozen
        assert len(published) == 1 and published[-1][0][1] > 0
        original_overlay = window.shape_view._image.copy()

        window.center_weight.setValue(2.0)
        assert not window.pick_button.isEnabled()
        _wait_for(lambda: not window.worker.busy)
        assert pipeline.shape_center_weight == 2.0
        assert len(published) == 2 and published[-1][0][1] < 0
        np.testing.assert_array_equal(pipeline.pick_pose.position, published[-1][0])
        assert not np.array_equal(window.shape_view._image, original_overlay)
        assert window.pick_button.isEnabled()
    finally:
        _wait_for(lambda: not window.worker.busy)
        window.close()
        app.processEvents()


def test_draw_shape_result_fills_sparse_gaps_for_display():
    # 30x20 mm slab sampled every 0.95 mm: some gaps are three shape pixels wide,
    # wider than the gaps the shape image fills itself.
    xs = np.arange(-0.015, 0.015 + 1e-9, 0.00095)
    ys = np.arange(-0.010, 0.010 + 1e-9, 0.00095)
    xx, yy = np.meshgrid(xs, ys)
    points = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, 0.2)))
    result = detect_shape_grasp(points)
    # The raw shape image really is perforated inside the silhouette.
    missing = result.contour_mask & ~result.shape.mask
    assert missing.sum() > 500
    rendered = draw_shape_result(result)
    interior = rendered[result.contour_mask]
    # No empty (black) lines remain inside the displayed silhouette, while
    # the stored shape image keeps its real, sparse points.
    assert (interior == 0).all(axis=1).sum() == 0
    assert (result.shape.image[missing] == 0).all()


def test_lowered_pregrasp_is_indicated_in_detection_text(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    mask = np.ones((32, 32), dtype=bool)
    frame = SimpleNamespace(seq=7, latest=lambda: SimpleNamespace(image=image))
    pipeline = SimpleNamespace(
        load_models=lambda progress: None, grasp_model='shape_contours',
        detection=None, wrist=None, pick_pose=None, pregrasp_note='')
    targets = SimpleNamespace(
        preliminary=np.array([0.38, -0.10, 0.75]),
        pre_grasp=np.array([0.38, -0.10, 0.877]),
        pre_grasp_requested=np.array([0.38, -0.10, 0.95]),
        num_points=10, height_lowered=True)
    detection = SimpleNamespace(
        image=image, masks=[mask], crop=(0, 0, 32, 32), selected=0,
        scores=[0.8], targets=targets)
    window = MainWindow(SimpleNamespace(kinect=frame, wrist=frame), pipeline)
    try:
        _wait_for(lambda: not window.worker.busy)
        window._show_detection(detection)
        text = window.status.text()
        assert 'WARNING: pre-grasp lowered from 0.950 m to 0.877 m' in text
        assert 'only because of its height (joint_slider limit)' in text
    finally:
        window.close()
        app.processEvents()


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
        detection=None, wrist=None, pick_pose=None, clear_table=lambda: None)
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
