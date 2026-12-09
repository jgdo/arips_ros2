"""Record wrist-camera stereo pairs on demand, without commanding the robot."""

import json
import time
from pathlib import Path
from tempfile import mkdtemp

import cv2
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rosidl_runtime_py.convert import message_to_ordereddict
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import Empty
from tf2_ros import Buffer, TransformException, TransformListener


class Recorder(Node):
    def __init__(self):
        super().__init__("wrist_stereo_recorder")
        self.output = Path(self.declare_parameter(
            "output_dir", "xyz_stereo_recording/scene_pairs",
        ).value).expanduser().resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.bridge = CvBridge()
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, None, spin_thread=True)
        self.image = self.info = self.pending = self.first_stamp = None
        self.received_at = 0.0
        self.create_subscription(Image, "/wrist_cam/image_rect", self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/wrist_cam/camera_info", self.on_info, qos_profile_sensor_data)
        self.create_service(Empty, "/trigger_first", self.on_first)
        self.create_service(Empty, "/trigger_second", self.on_second)
        self.get_logger().info(f"Recording wrist image pairs to {self.output}")

    def on_image(self, image):
        self.image = image
        self.received_at = time.monotonic()

    def on_info(self, info):
        self.info = info

    def save(self, directory, name):
        image, info = self.image, self.info
        if image is None or info is None or time.monotonic() - self.received_at > 2.0:
            raise ValueError("Waiting for a live wrist image and CameraInfo")
        stamp = Time.from_msg(image.header.stamp)
        frame = image.header.frame_id
        if not frame or stamp.nanoseconds == 0:
            raise ValueError("Wrist image needs a frame ID and acquisition timestamp")
        if frame != info.header.frame_id or (image.width, image.height) != (info.width, info.height):
            raise ValueError("Wrist image and CameraInfo frame or dimensions differ")
        if name == "second" and stamp <= self.first_stamp:
            raise ValueError("No image newer than the first capture; retry trigger_second")
        pose = self.tf.lookup_transform("base_link", frame, stamp, Duration(seconds=1.0)).transform
        t, q = pose.translation, pose.rotation
        calibration = message_to_ordereddict(info)
        calibration["frame_id"] = info.header.frame_id  # Also read by existing offline tools.
        metadata = {
            "stamp": {"sec": image.header.stamp.sec, "nanosec": image.header.stamp.nanosec},
            "frame_id": frame,
            "base_frame": "base_link",
            "encoding": image.encoding,
            "translation": [t.x, t.y, t.z],
            "rotation_xyzw": [q.x, q.y, q.z, q.w],
            "camera_info": calibration,
        }
        color = self.bridge.imgmsg_to_cv2(image, "bgr8")
        if not cv2.imwrite(str(directory / f"{name}.png"), color):
            raise OSError(f"Could not write {name}.png")
        (directory / f"{name}.json").write_text(json.dumps(metadata, indent=2) + "\n")
        return stamp

    def on_first(self, request, response):
        self.pending = self.first_stamp = None
        try:
            directory = Path(mkdtemp(prefix=".pair-", dir=self.output))
            self.first_stamp = self.save(directory, "first")
            self.pending = directory
            self.get_logger().info("Saved first view; move the wrist and call /trigger_second")
        except (TransformException, CvBridgeError, cv2.error, OSError, ValueError) as exc:
            self.get_logger().error(f"Could not record first view: {exc}")
        return response

    def on_second(self, request, response):
        if self.pending is None:
            self.get_logger().error("Call /trigger_first before recording a second view")
            return response
        try:
            self.save(self.pending, "second")
            pair = self.pending.with_name(self.pending.name.removeprefix("."))
            self.pending.rename(pair)
            self.pending = self.first_stamp = None
            self.get_logger().info(f"Saved pair: {pair}")
        except (TransformException, CvBridgeError, cv2.error, OSError, ValueError) as exc:
            self.get_logger().error(f"Could not record second view: {exc}")
        return response


def main():
    rclpy.init()
    node = Recorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
