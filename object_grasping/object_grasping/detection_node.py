"""ROS 2 service node for text-prompted object detection and segmentation (SAM3-LiteText)."""

import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from arips_object_grasping_msgs.msg import BoundingBox2D, DetectedObject
from arips_object_grasping_msgs.srv import DetectObject

from object_grasping.msg_utils import image_msg_to_rgb, mask_to_image_msg


class DetectionNode(Node):
    def __init__(self, segmenter=None):
        super().__init__('object_detection')
        self.declare_parameters(namespace='', parameters=[
            ('service_name', 'detect_object'),
            ('sam3_model', 'vil-uob/sam3-litetext-s0'),
            ('sam3_threshold', 0.4),
            ('sam3_mask_threshold', 0.5),
            ('device', 'cuda'),
        ])
        self._lock = threading.Lock()
        if segmenter is not None:
            self._segmenter = segmenter
        else:
            model_id = self.get_parameter('sam3_model').value
            device = self.get_parameter('device').value
            threshold = float(self.get_parameter('sam3_threshold').value)
            mask_threshold = float(self.get_parameter('sam3_mask_threshold').value)
            self.get_logger().info(
                f'Loading SAM3-LiteText "{model_id}" on {device} '
                f'(threshold={threshold}, mask_threshold={mask_threshold}) ...')
            from object_grasping.segmentation import Sam3LiteTextSegmenter
            self._segmenter = Sam3LiteTextSegmenter(
                model_id=model_id,
                device=device,
                threshold=threshold,
                mask_threshold=mask_threshold,
            )

        service_name = self.get_parameter('service_name').value
        self._srv = self.create_service(DetectObject, service_name, self._handle_detect)
        self.get_logger().info(f'Object detection service ready at "{service_name}"')

    def _handle_detect(self, request, response):
        prompt = request.prompt.strip()
        if not prompt:
            response.success = False
            response.found = False
            response.error_message = 'Prompt must not be empty'
            return response

        try:
            image_rgb = image_msg_to_rgb(request.image)
        except Exception as error:
            response.success = False
            response.found = False
            response.error_message = f'Invalid input image: {error}'
            self.get_logger().error(response.error_message)
            return response

        start = time.monotonic()
        try:
            with self._lock:
                segmentation = self._segmenter.segment(image_rgb, prompt)
        except Exception as error:
            response.success = False
            response.found = False
            response.error_message = f'Segmentation failed: {error}'
            self.get_logger().error(response.error_message)
            return response

        detections = []
        for mask, score, box in zip(segmentation.masks, segmentation.scores, segmentation.boxes):
            det = DetectedObject()
            det.mask = mask_to_image_msg(mask, header=request.image.header)
            det.bbox = BoundingBox2D(
                x_min=float(box[0]),
                y_min=float(box[1]),
                x_max=float(box[2]),
                y_max=float(box[3]),
            )
            det.score = float(score)
            detections.append(det)

        response.success = True
        response.found = len(detections) > 0
        response.detections = detections
        response.error_message = ''
        elapsed = time.monotonic() - start
        self.get_logger().info(
            f'Detected {len(detections)} instance(s) for "{prompt}" in {elapsed:.2f} s')
        return response


def main(args=None):
    rclpy.init(args=args)
    node = DetectionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
