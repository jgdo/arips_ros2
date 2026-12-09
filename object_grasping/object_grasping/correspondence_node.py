"""ROS 2 service node for cross-view object correspondence matching (CCMP)."""

import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from arips_object_grasping_msgs.srv import MatchCorrespondence

from object_grasping.msg_utils import image_msg_to_mask, image_msg_to_rgb, mask_to_image_msg


class CorrespondenceNode(Node):
    def __init__(self, matcher=None):
        super().__init__('correspondence_matching')
        self.declare_parameters(namespace='', parameters=[
            ('service_name', 'match_correspondence'),
            ('ccmp_path', '/home/rosuser/colcon_ws/models/ccmp'),
            ('ccmp_weights_path', ''),
            ('ccmp_image_size', 512),
            ('ccmp_mask_threshold', 0.5),
            ('ccmp_ttt_iters', 0),
            ('ccmp_ttt_layers', 11),
            ('ccmp_ttt_lr', 5e-6),
            ('device', 'cuda'),
        ])
        self._lock = threading.Lock()
        if matcher is not None:
            self._matcher = matcher
        else:
            ccmp_path = self.get_parameter('ccmp_path').value
            weights_path = self.get_parameter('ccmp_weights_path').value or None
            device = self.get_parameter('device').value
            image_size = int(self.get_parameter('ccmp_image_size').value)
            mask_threshold = float(self.get_parameter('ccmp_mask_threshold').value)
            ttt_iters = int(self.get_parameter('ccmp_ttt_iters').value)
            ttt_layers = int(self.get_parameter('ccmp_ttt_layers').value)
            ttt_lr = float(self.get_parameter('ccmp_ttt_lr').value)
            self.get_logger().info(
                f'Loading CCMP from "{ccmp_path}" on {device} (ttt_iters={ttt_iters}) ...')
            if ttt_iters > 0:
                self.get_logger().warn(
                    f'ccmp_ttt_iters={ttt_iters}: test-time training runs two forward '
                    'passes and a backward pass per iteration (about 0.3 s each on an '
                    'RTX 3090), so one match takes seconds instead of about 0.1 s. '
                    'Leave it at 0 unless that accuracy trade-off is wanted.')
            from object_grasping.correspondence import CcmpMatcher
            self._matcher = CcmpMatcher(
                ccmp_path=ccmp_path,
                weights_path=weights_path,
                device=device,
                image_size=image_size,
                mask_threshold=mask_threshold,
                ttt_iters=ttt_iters,
                ttt_layers=ttt_layers,
                ttt_lr=ttt_lr,
            )

        service_name = self.get_parameter('service_name').value
        self._srv = self.create_service(MatchCorrespondence, service_name, self._handle_match)
        self.get_logger().info(f'Correspondence matching service ready at "{service_name}"')

    def _handle_match(self, request, response):
        try:
            source_rgb = image_msg_to_rgb(request.source_image)
            source_mask = image_msg_to_mask(request.source_mask)
            target_rgb = image_msg_to_rgb(request.target_image)
        except Exception as error:
            response.success = False
            response.error_message = f'Invalid input image or mask: {error}'
            self.get_logger().error(response.error_message)
            return response

        if source_mask.shape != source_rgb.shape[:2]:
            response.success = False
            response.error_message = (
                f'Source mask shape {source_mask.shape} does not match source image '
                f'size {source_rgb.shape[:2]}')
            self.get_logger().error(response.error_message)
            return response

        start = time.monotonic()
        try:
            with self._lock:
                correspondence = self._matcher.match(source_rgb, source_mask, target_rgb)
        except Exception as error:
            response.success = False
            response.error_message = f'Correspondence matching failed: {error}'
            self.get_logger().error(response.error_message)
            return response

        response.success = True
        response.error_message = ''
        response.target_mask = mask_to_image_msg(
            correspondence.mask, header=request.target_image.header)
        response.visibility = float(correspondence.visibility)
        elapsed = time.monotonic() - start
        self.get_logger().info(
            f'Matched object: mask {int(correspondence.mask.sum())} px, '
            f'visibility {response.visibility:.2f} in {elapsed:.2f} s')
        return response


def main(args=None):
    rclpy.init(args=args)
    node = CorrespondenceNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
