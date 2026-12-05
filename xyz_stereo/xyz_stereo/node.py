"""ROS 2 adapter for motion stereo from a single calibrated, moving camera."""

from array import array

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_srvs.srv import Empty
from tf2_ros import Buffer, TransformException, TransformListener

from .stereo import MotionStereoReconstructor, StereoReconstructor, rotation_from_xyzw


def _calibration(image, info, rectified):
    if not image.header.frame_id or image.header.frame_id != info.header.frame_id:
        raise ValueError("Image and CameraInfo must name the same optical frame")
    if (image.width, image.height) != (info.width, info.height):
        raise ValueError("Image and CameraInfo sizes differ")
    roi = info.roi
    if (info.binning_x > 1 or info.binning_y > 1 or roi.x_offset or roi.y_offset
            or (roi.width, roi.height) not in ((0, 0), (info.width, info.height))):
        raise ValueError("Use full-frame unbinned images with their calibration")
    if rectified:
        k = np.asarray(info.p, dtype=np.float64).reshape(3, 4)[:, :3]
        if not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
            raise ValueError("CameraInfo must contain valid rectified intrinsics (P)")
        return k, np.zeros(5)
    if info.distortion_model not in ("plumb_bob", "rational_polynomial", ""):
        raise ValueError(f"Unsupported distortion model: {info.distortion_model}")
    if not info.distortion_model and any(info.d):
        raise ValueError("A distortion model is required for nonzero coefficients")
    k = np.asarray(info.k, dtype=np.float64).reshape(3, 3)
    if not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("CameraInfo must contain valid raw intrinsics (K)")
    d = np.asarray(info.d, dtype=np.float64)
    if not np.isfinite(d).all():
        raise ValueError("CameraInfo distortion coefficients must be finite")
    return k, d


class Capture:
    """A triggered view: BGR and mono image, calibration and camera pose in the base frame."""

    def __init__(self, header, size, color, k, d, rotation, translation):
        self.header = header
        self.size = size
        self.color = color
        self.image = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        self.k = k
        self.d = d
        self.rotation = rotation
        self.translation = translation


def reconstruct(first, second, method, options):
    """Return points in the second camera frame, their BGR colors and the baseline T."""
    if first.header.frame_id != second.header.frame_id:
        raise ValueError("Both images must come from the same camera frame")
    if first.size != second.size:
        raise ValueError("Both images must have the same resolution")
    # Relative translation in second camera coordinates, p_second = p_first + T.
    # Orientation changes are ignored (R = I).
    t = second.rotation.T @ (first.translation - second.translation)
    if method == "sgbm":
        points, colors = StereoReconstructor(
            first.size, first.k, first.d, second.k, second.d, np.eye(3), t, **options,
        ).reconstruct(first.image, second.image, first.color)
    else:
        first_image, second_image, first_color = (
            cv2.undistort(image, c.k, c.d) if np.any(c.d) else image
            for c, image in ((first, first.image), (second, second.image), (first, first.color))
        )
        points, colors = MotionStereoReconstructor(first.size, first.k, t, **options).reconstruct(
            first_image, second_image, first_color,
        )
    return (points + t).astype("<f4"), colors, t


def cloud_message(header, points, colors):
    """PointCloud2 with x, y, z and RViz-style packed rgb from BGR colors."""
    cloud = np.empty(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
    cloud["x"], cloud["y"], cloud["z"] = points.T
    b, g, r = (colors[:, i].astype(np.uint32) for i in range(3))
    cloud["rgb"] = (r << 16) | (g << 8) | b
    message = PointCloud2(
        header=header, height=1, width=len(cloud),
        fields=[PointField(name=name, offset=4*i, datatype=PointField.FLOAT32, count=1)
                for i, name in enumerate(("x", "y", "z", "rgb"))],
        is_bigendian=False, point_step=16, row_step=16*len(cloud), is_dense=True,
    )
    message.data = array("B", cloud.tobytes())
    return message


class StereoCloudNode(Node):
    def __init__(self):
        super().__init__("stereo_cloud")
        defaults = {
            "image": "image_raw",
            "camera_info": "camera_info",
            "base_frame": "base_link",
            "cloud_topic": "points",
            "tf_timeout": 0.5,
            "rectified": True,
            "method": "flow",
            "max_depth": 30.0,
            "min_parallax_deg": 1.0,
            "flow_consistency_px": 1.0,
            "num_disparities": 64,
            "block_size": 5,
            "rectification_alpha": 0.0,
        }
        config = {
            key: self.declare_parameter(key, value, ParameterDescriptor(read_only=True)).value
            for key, value in defaults.items()
        }
        self.base_frame = config["base_frame"]
        self.tf_timeout = Duration(seconds=config["tf_timeout"])
        self.rectified = config["rectified"]
        self.method = config["method"]
        if self.method == "flow":
            self.options = {
                "max_depth": config["max_depth"],
                "min_parallax_deg": config["min_parallax_deg"],
                "consistency_px": config["flow_consistency_px"],
            }
        elif self.method == "sgbm":
            self.options = {
                "num_disparities": config["num_disparities"],
                "block_size": config["block_size"],
                "max_depth": config["max_depth"],
                "alpha": config["rectification_alpha"],
            }
        else:
            raise ValueError("method must be 'flow' or 'sgbm'")
        self.bridge = CvBridge()
        self.tf = Buffer()
        # Own spin thread so lookups with a timeout can block inside service callbacks.
        self.listener = TransformListener(self.tf, self, spin_thread=True)
        self.cloud = self.create_publisher(PointCloud2, config["cloud_topic"], qos_profile_sensor_data)
        self.latest_image = None
        self.latest_info = None
        self.create_subscription(Image, config["image"], self.on_image, qos_profile_sensor_data)
        self.create_subscription(
            CameraInfo, config["camera_info"], self.on_info, qos_profile_sensor_data,
        )
        self.first = None
        self.second = None
        self.create_service(Empty, "trigger_first", self.on_trigger_first)
        self.create_service(Empty, "trigger_second", self.on_trigger_second)

    def on_image(self, msg):
        self.latest_image = msg

    def on_info(self, msg):
        self.latest_info = msg

    def capture(self):
        image, info = self.latest_image, self.latest_info
        if image is None or info is None:
            raise ValueError("No image and camera_info received yet")
        k, d = _calibration(image, info, self.rectified)
        tf = self.tf.lookup_transform(
            self.base_frame, image.header.frame_id, Time.from_msg(image.header.stamp),
            self.tf_timeout,
        ).transform
        q = (tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w)
        t = (tf.translation.x, tf.translation.y, tf.translation.z)
        return Capture(
            image.header, (image.width, image.height),
            self.bridge.imgmsg_to_cv2(image, desired_encoding="bgr8"),
            k, d, rotation_from_xyzw(q), np.asarray(t, dtype=np.float64),
        )

    def on_trigger_first(self, request, response):
        try:
            capture = self.capture()
        except (TransformException, CvBridgeError, ValueError) as exc:
            self.get_logger().error(f"Cannot capture first image: {exc}")
            return response
        self.first, self.second = capture, None
        self.get_logger().info(f"Captured first image at {capture.translation.round(3).tolist()}")
        return response

    def on_trigger_second(self, request, response):
        if self.first is None:
            self.get_logger().error("Cannot capture second image: trigger_first first")
            return response
        try:
            capture = self.capture()
        except (TransformException, CvBridgeError, ValueError) as exc:
            self.get_logger().error(f"Cannot capture second image: {exc}")
            return response
        self.second = capture
        self.get_logger().info(f"Captured second image at {capture.translation.round(3).tolist()}")
        self.publish_cloud()
        return response

    def publish_cloud(self):
        first, second = self.first, self.second
        try:
            points, colors, t = reconstruct(first, second, self.method, self.options)
        except (cv2.error, ValueError) as exc:
            self.get_logger().error(f"Stereo reconstruction failed: {exc}")
            return
        self.cloud.publish(cloud_message(second.header, points, colors))
        self.get_logger().info(
            f"Published {len(points)} points, baseline {np.linalg.norm(t):.3f} m"
        )


def main(args=None):
    rclpy.init(args=args)
    node = StereoCloudNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
