import threading

import numpy as np
import pytest
import rclpy
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import Image

from arips_object_grasping_msgs.srv import DetectObject, MatchCorrespondence

from object_grasping.correspondence import Correspondence
from object_grasping.correspondence_node import CorrespondenceNode
from object_grasping.detection_node import DetectionNode
from object_grasping.msg_utils import (
    image_msg_to_mask, image_msg_to_rgb, mask_to_image_msg, rgb_to_image_msg)
from object_grasping.ros_interface import GraspNode, RosError
from object_grasping.segmentation import Segmentation


class _StubSegmenter:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def segment(self, image_rgb, prompt):
        self.calls.append((image_rgb.copy(), prompt))
        return self.result


class _StubMatcher:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def match(self, source_rgb, source_mask, target_rgb):
        self.calls.append((source_rgb.copy(), source_mask.copy(), target_rgb.copy()))
        return self.result


def test_msg_utils_rgb_and_mask_roundtrip():
    rgb = np.zeros((12, 16, 3), dtype=np.uint8)
    rgb[2:5, 3:7] = (10, 120, 240)
    rgb_msg = rgb_to_image_msg(rgb)
    assert rgb_msg.encoding == 'rgb8'
    np.testing.assert_array_equal(image_msg_to_rgb(rgb_msg), rgb)

    mask = np.zeros((12, 16), dtype=bool)
    mask[3:6, 4:8] = True
    mask_msg = mask_to_image_msg(mask)
    assert mask_msg.encoding == 'mono8'
    np.testing.assert_array_equal(image_msg_to_mask(mask_msg), mask)


def test_msg_utils_rejects_empty():
    with pytest.raises(ValueError):
        image_msg_to_rgb(Image())
    with pytest.raises(ValueError):
        image_msg_to_mask(Image())


def test_detection_and_correspondence_services_end_to_end():
    src_img = np.full((24, 32, 3), 42, dtype=np.uint8)
    tgt_img = np.full((30, 40, 3), 99, dtype=np.uint8)

    det_mask_0 = np.zeros((24, 32), dtype=bool)
    det_mask_0[4:12, 6:18] = True
    det_mask_1 = np.zeros((24, 32), dtype=bool)
    det_mask_1[14:20, 2:10] = True
    seg_result = Segmentation(
        masks=np.stack([det_mask_0, det_mask_1], axis=0),
        scores=np.array([0.92, 0.61], dtype=np.float32),
        boxes=np.array([[6.0, 4.0, 18.0, 12.0], [2.0, 14.0, 10.0, 20.0]], dtype=np.float32),
    )

    tgt_mask = np.zeros((30, 40), dtype=bool)
    tgt_mask[8:16, 10:22] = True
    corr_result = Correspondence(mask=tgt_mask, probability=None, visibility=0.87)

    segmenter = _StubSegmenter(seg_result)
    matcher = _StubMatcher(corr_result)

    rclpy.init()
    det_node = DetectionNode(segmenter=segmenter)
    corr_node = CorrespondenceNode(matcher=matcher)
    grasp_node = GraspNode()

    executor = MultiThreadedExecutor()
    for node in (det_node, corr_node, grasp_node):
        executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        seg = grasp_node.detect_object(src_img, 'tape')
        assert len(segmenter.calls) == 1
        assert segmenter.calls[0][1] == 'tape'
        np.testing.assert_array_equal(seg.masks, seg_result.masks)
        np.testing.assert_allclose(seg.scores, seg_result.scores, atol=1e-6)
        np.testing.assert_allclose(seg.boxes, seg_result.boxes, atol=1e-6)

        # Empty detection result
        segmenter.result = Segmentation(
            masks=np.zeros((0, 24, 32), dtype=bool),
            scores=np.zeros(0, dtype=np.float32),
            boxes=np.zeros((0, 4), dtype=np.float32),
        )
        empty_seg = grasp_node.detect_object(src_img, 'banana')
        assert len(empty_seg.scores) == 0
        assert empty_seg.masks.shape == (0, 24, 32)
        assert empty_seg.boxes.shape == (0, 4)

        # Empty prompt rejected by service
        with pytest.raises(RosError, match='Prompt must not be empty'):
            grasp_node.detect_object(src_img, '   ')

        # Correspondence matching
        corr = grasp_node.match_correspondence(src_img, det_mask_0, tgt_img)
        assert len(matcher.calls) == 1
        np.testing.assert_array_equal(matcher.calls[0][1], det_mask_0)
        np.testing.assert_array_equal(corr.mask, tgt_mask)
        assert corr.visibility == pytest.approx(0.87, abs=1e-5)

        # Mismatched mask size rejected by service
        wrong_mask = np.zeros((10, 10), dtype=bool)
        with pytest.raises(RosError, match='does not match source image'):
            grasp_node.match_correspondence(src_img, wrong_mask, tgt_img)
    finally:
        executor.shutdown()
        for node in (det_node, corr_node, grasp_node):
            node.destroy_node()
        rclpy.shutdown()
        thread.join(timeout=2.0)


def test_service_message_types_have_expected_fields():
    det_req = DetectObject.Request()
    det_res = DetectObject.Response()
    assert hasattr(det_req, 'image') and hasattr(det_req, 'prompt')
    assert hasattr(det_res, 'success') and hasattr(det_res, 'found')
    assert hasattr(det_res, 'detections') and hasattr(det_res, 'error_message')

    corr_req = MatchCorrespondence.Request()
    corr_res = MatchCorrespondence.Response()
    assert hasattr(corr_req, 'source_image')
    assert hasattr(corr_req, 'source_mask')
    assert hasattr(corr_req, 'target_image')
    assert hasattr(corr_res, 'success')
    assert hasattr(corr_res, 'target_mask')
    assert hasattr(corr_res, 'visibility')
    assert hasattr(corr_res, 'error_message')
