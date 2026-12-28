"""Switch the Kinect layer of the Nav2 costmaps off while a door action runs."""

import functools
import threading
import time

from rclpy.callback_groups import ReentrantCallbackGroup
from std_srvs.srv import SetBool


class KinectPause:
    """
    Keep the door leaf, the door frame and the robot's own arm out of the costmaps.

    Kinect marks outlive the action by several seconds and would block the next drive. Switching
    the layer off also deletes its marks. The node needs a MultiThreadedExecutor, and the action
    server a reentrant callback group.
    """

    def __init__(self, node):
        self._node = node
        # Services of the voxel layers. An empty name disables the feature.
        node.declare_parameter('kinect_toggle_services', [
            '/local_costmap/pointcloud/toggle_enabled',
            '/global_costmap/pointcloud/toggle_enabled',
        ])
        names = node.get_parameter('kinect_toggle_services').value
        group = ReentrantCallbackGroup()
        self._clients = [
            node.create_client(SetBool, name, callback_group=group) for name in names if name]
        self._lock = threading.Lock()
        self._running = 0

    def wrap(self, execute):
        """Return an execute callback that runs `execute` with the Kinect layer off."""
        @functools.wraps(execute)
        def paused(goal_handle):
            with self._lock:
                self._running += 1
                if self._running == 1:
                    self._switch(False)
            try:
                return execute(goal_handle)
            finally:
                # Before the result is sent, so the next drive starts with the Kinect.
                with self._lock:
                    self._running -= 1
                    if self._running == 0:
                        failed = self._switch(True)
                        if failed and (failed := self._switch(True, failed)):
                            names = ', '.join(client.srv_name for client in failed)
                            self._node.get_logger().error(
                                f'The Kinect may still be off in the costmaps: {names}')
        return paused

    def _switch(self, enabled, clients=None, timeout=1.0):
        """Call all services at once and return the available ones that did not confirm."""
        calls = []
        for client in self._clients if clients is None else clients:
            if client.service_is_ready():
                calls.append((client, client.call_async(SetBool.Request(data=enabled))))
            elif not enabled:
                self._node.get_logger().warning(
                    f'{client.srv_name} is not available, the Kinect layer stays as it is')
        deadline = time.monotonic() + timeout
        while not all(call.done() for _, call in calls) and time.monotonic() < deadline:
            time.sleep(0.005)
        failed = []
        for client, call in calls:
            if not call.done():
                client.remove_pending_request(call)
            if not call.done() or call.result() is None or not call.result().success:
                failed.append(client)
        if failed and not enabled:
            self._node.get_logger().warning('Could not switch off the Kinect layer')
        return failed
