import time
from queue import Queue

import pytest

rclpy = pytest.importorskip("rclpy")

from geometry_msgs.msg import TransformStamped
from rclpy.executors import MultiThreadedExecutor
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import Empty

from xyz_stereo.node import StereoCloudNode


def test_triggers_wait_for_fresh_images(monkeypatch):
    with rclpy.init(
        domain_id=42, args=["--ros-args", "-p", "method:=sgbm", "-p", "image_timeout:=2.0"],
    ):
        stereo = StereoCloudNode()
        client = rclpy.create_node("stereo_trigger_test")
        executor = MultiThreadedExecutor(num_threads=2)
        executor.add_node(stereo)
        executor.add_node(client)
        images = client.create_publisher(Image, "image_raw", 10)
        infos = client.create_publisher(CameraInfo, "camera_info", 10)
        first = client.create_client(Empty, "trigger_first")
        second = client.create_client(Empty, "trigger_second")

        transform = TransformStamped()
        transform.header.frame_id = "base_link"
        transform.child_frame_id = "camera_optical"
        transform.transform.rotation.w = 1.0
        stereo.tf.set_transform_static(transform, "test")

        # Observe when the real service callback starts waiting, so the test
        # can publish delayed frames without relying on fixed sleeps.
        started = Queue()
        capture = stereo.capture

        def capture_view(stamp):
            started.put(stamp)
            return capture(stamp)

        published = []
        monkeypatch.setattr(stereo, "capture", capture_view)
        monkeypatch.setattr(stereo, "publish_cloud", lambda: published.append(stereo.second))

        def spin_until(predicate):
            deadline = time.monotonic() + 5.0
            while not predicate() and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=0.01)
            assert predicate()

        def publish_image(stamp):
            image = Image(width=1, height=1, encoding="bgr8", step=3, data=[0, 0, 0])
            image.header.frame_id = "camera_optical"
            image.header.stamp = stamp.to_msg()
            images.publish(image)
            spin_until(lambda: stereo.latest_image is not None
                       and stereo.latest_image.header.stamp == image.header.stamp)

        try:
            spin_until(lambda: first.service_is_ready() and second.service_is_ready()
                       and images.get_subscription_count() and infos.get_subscription_count())
            info = CameraInfo(width=1, height=1)
            info.header.frame_id = "camera_optical"
            info.p = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            infos.publish(info)
            spin_until(lambda: stereo.latest_info is not None)
            publish_image(client.get_clock().now())

            for service, view in [(first, "first"), (second, "second")]:
                future = service.call_async(Empty.Request())
                spin_until(lambda: not started.empty())
                trigger_stamp = started.get_nowait()

                # Received after the trigger, but acquired before it.
                publish_image(Time(nanoseconds=trigger_stamp.nanoseconds - 1))
                assert getattr(stereo, view) is None
                assert not future.done()

                publish_image(trigger_stamp)  # Equality qualifies.
                spin_until(future.done)
                assert future.result() is not None
                assert getattr(stereo, view).header.stamp == trigger_stamp.to_msg()

            assert published == [stereo.second]
            previous_capture = stereo.second
            future = second.call_async(Empty.Request())
            spin_until(future.done)
            assert future.result() is not None
            assert stereo.second is previous_capture
            assert published == [previous_capture]
        finally:
            executor.shutdown()
            client.destroy_node()
            stereo.destroy_node()
