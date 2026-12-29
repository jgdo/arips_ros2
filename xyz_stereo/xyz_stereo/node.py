"""ROS 2 adapter for motion stereo from a single calibrated, moving camera."""

import math
import time
import warnings
from array import array
from threading import Condition

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_srvs.srv import Empty
from tf2_ros import Buffer, TransformException, TransformListener

from . import stereo
from .learned import DEFAULT_S2M2_ROOT
from .stereo import rotation_from_xyzw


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
    """A triggered view: undistorted BGR image, intrinsics and camera pose in the base frame."""

    def __init__(self, header, color, k, d, rotation, translation):
        self.header = header
        self.color = cv2.undistort(color, k, d) if np.any(d) else color
        self.k = k
        self.rotation = rotation
        self.translation = translation


def reconstruct(first, second, method, options, learned=None):
    """Return points in the second camera frame, their BGR colors and the stereo result."""
    if first.header.frame_id != second.header.frame_id:
        raise ValueError("Both images must come from the same camera frame")
    if first.color.shape != second.color.shape:
        raise ValueError("Both images must have the same resolution")
    # Measured relative pose, p_second = r @ p_first + t.
    r = second.rotation.T @ first.rotation
    t = second.rotation.T @ (first.translation - second.translation)
    result = stereo.reconstruct(
        first.color, second.color, first.k, r, t, method=method, learned=learned, **options)
    points = result.points @ result.rotation.T + result.translation
    return points.astype("<f4"), result.colors, result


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
            "image_timeout": 2.0,
            "tf_timeout": 1.0,
            "rectified": True,
            "method": "s2m2",
            "s2m2_root": DEFAULT_S2M2_ROOT,
            "stereo_size": [960, 608],
            "tensorrt": True,
            "refine_pose": True,
            "blackout": True,
            "max_depth": 30.0,
            "min_parallax_deg": 0.5,
            "flow_consistency_px": 1.0,
            "num_disparities": 256,
            "block_size": 5,
        }
        config = {
            key: self.declare_parameter(key, value, ParameterDescriptor(read_only=True)).value
            for key, value in defaults.items()
        }
        self.base_frame = config["base_frame"]
        self.image_timeout = config["image_timeout"]
        if not math.isfinite(self.image_timeout) or self.image_timeout <= 0.0:
            raise ValueError("image_timeout must be finite and positive")
        self.tf_timeout = Duration(seconds=config["tf_timeout"])
        self.rectified = config["rectified"]
        self.method = config["method"]
        if self.method not in stereo.METHODS:
            raise ValueError(f"method must be one of {stereo.METHODS}")
        if config["num_disparities"] <= 0 or config["num_disparities"] % 16:
            raise ValueError("num_disparities must be a positive multiple of 16")
        if config["block_size"] < 1 or config["block_size"] % 2 == 0:
            raise ValueError("block_size must be odd and positive")
        stereo_size = tuple(config["stereo_size"])
        if len(stereo_size) != 2 or any(side < 64 or side % 32 for side in stereo_size):
            raise ValueError("stereo_size must be [width, height] in multiples of 32")
        self.options = {
            "refine_pose_from_images": config["refine_pose"],
            "blackout": config["blackout"],
            "max_depth": config["max_depth"],
            "min_parallax_deg": config["min_parallax_deg"],
            "consistency_px": config["flow_consistency_px"],
            "num_disparities": config["num_disparities"],
            "block_size": config["block_size"],
            "stereo_size": stereo_size,
        }
        self.learned = None
        if self.method in stereo.LEARNED:
            try:
                from .learned import Models
                self.learned = Models(config["s2m2_root"], tensorrt=config["tensorrt"])
                self.get_logger().info(
                    f"Loading '{self.method}' models; building a TensorRT engine for a new "
                    "stereo_size or GPU takes a few minutes, once")
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", UserWarning)
                    backend = self.learned.load(self.method, stereo_size)
                for warning in caught:
                    if "TensorRT" in str(warning.message):
                        self.get_logger().warning(str(warning.message))
                self.get_logger().info(
                    f"Loaded '{self.method}' models on {self.learned.device}"
                    + (f", S2M2 runs in {backend}" if backend else ""))
            except (ImportError, OSError, RuntimeError) as exc:
                self.get_logger().warning(
                    f"Cannot use method '{self.method}' ({exc}); falling back to 'sgbm'")
                self.method, self.learned = "sgbm", None
        self.bridge = CvBridge()
        self.tf = Buffer()
        # Private node on its own spin thread so lookups with a timeout keep
        # receiving TF while service callbacks block on the main executor.
        self.listener = TransformListener(self.tf, None, spin_thread=True)
        self.cloud = self.create_publisher(PointCloud2, config["cloud_topic"], qos_profile_sensor_data)
        self.image_ready = Condition()
        self.latest_image = None
        self.latest_info = None
        self.create_subscription(
            Image, config["image"], self.on_image, qos_profile_sensor_data,
        )
        self.create_subscription(
            CameraInfo, config["camera_info"], self.on_info, qos_profile_sensor_data,
        )
        self.first = None
        self.second = None
        # Serialize triggers without blocking image, CameraInfo or clock callbacks.
        self.trigger_callbacks = MutuallyExclusiveCallbackGroup()
        self.create_service(
            Empty, "trigger_first", self.on_trigger_first, callback_group=self.trigger_callbacks,
        )
        self.create_service(
            Empty, "trigger_second", self.on_trigger_second, callback_group=self.trigger_callbacks,
        )

    def on_image(self, msg):
        with self.image_ready:
            self.latest_image = msg
            self.image_ready.notify()

    def on_info(self, msg):
        with self.image_ready:
            self.latest_info = msg
            self.image_ready.notify()

    def capture(self, trigger_stamp):
        def have_fresh_image():
            return (self.latest_image is not None
                    and Time.from_msg(self.latest_image.header.stamp) >= trigger_stamp)

        with self.image_ready:
            if not self.image_ready.wait_for(
                lambda: have_fresh_image() and self.latest_info is not None,
                timeout=self.image_timeout,
            ):
                if not have_fresh_image():
                    raise ValueError(f"No image stamped at or after the trigger within {self.image_timeout:g} s")
                raise ValueError(f"No CameraInfo received within {self.image_timeout:g} s")
            image, info = self.latest_image, self.latest_info
        k, d = _calibration(image, info, self.rectified)
        tf = self.tf.lookup_transform(
            self.base_frame, image.header.frame_id, Time.from_msg(image.header.stamp),
            self.tf_timeout,
        ).transform
        q = (tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w)
        t = (tf.translation.x, tf.translation.y, tf.translation.z)
        return Capture(
            image.header, self.bridge.imgmsg_to_cv2(image, desired_encoding="bgr8"),
            k, d, rotation_from_xyzw(q), np.asarray(t, dtype=np.float64),
        )

    def on_trigger_first(self, request, response):
        trigger_stamp = self.get_clock().now()
        try:
            capture = self.capture(trigger_stamp)
        except (TransformException, CvBridgeError, ValueError) as exc:
            self.get_logger().error(f"Cannot capture first image: {exc}")
            return response
        self.first, self.second = capture, None
        self.get_logger().info(f"Captured first image at {capture.translation.round(3).tolist()}")
        return response

    def on_trigger_second(self, request, response):
        trigger_stamp = self.get_clock().now()
        if self.first is None:
            self.get_logger().error("Cannot capture second image: trigger_first first")
            return response
        try:
            capture = self.capture(trigger_stamp)
        except (TransformException, CvBridgeError, ValueError) as exc:
            self.get_logger().error(f"Cannot capture second image: {exc}")
            return response
        self.second = capture
        self.get_logger().info(f"Captured second image at {capture.translation.round(3).tolist()}")
        self.publish_cloud()
        return response

    def publish_cloud(self):
        first, second = self.first, self.second
        start = time.perf_counter()
        try:
            points, colors, result = reconstruct(
                first, second, self.method, self.options, self.learned)
        except (cv2.error, ValueError, RuntimeError) as exc:
            self.get_logger().error(f"Stereo reconstruction failed: {exc}")
            return
        self.cloud.publish(cloud_message(second.header, points, colors))
        baseline = np.linalg.norm(result.translation)
        self.get_logger().info(
            f"Published {len(points)} points with '{result.method}' in "
            f"{1000 * (time.perf_counter() - start):.0f} ms, baseline {baseline:.3f} m, "
            f"epipolar residual {result.epipolar_px:.2f} px"
        )
        if result.method != self.method:
            self.get_logger().warning(
                f"Camera motion cannot be rectified for '{self.method}', used '{result.method}'")
        if baseline < 0.02:
            self.get_logger().warning(
                "Baseline below 2 cm: depth scale depends on millimetre-accurate TF, move further")


def main(args=None):
    rclpy.init(args=args)
    node = StereoCloudNode()
    try:
        rclpy.spin(node, executor=MultiThreadedExecutor(num_threads=2))
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
