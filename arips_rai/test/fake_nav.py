"""Fake navigation for tests: /navigate_to_pose, /semantic_map and the TF of the robot."""

import math
import threading
import time

import rclpy
from arips_semantic_map_msgs.msg import Location, Point2D, SemanticMap
from geometry_msgs.msg import TransformStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile
from tf2_ros import TransformBroadcaster

LOCATIONS = [
    Location(names=['office', 'büro'], position=Point2D(x=-1.0, y=0.5), yaw_deg=90.0),
    Location(names=['hallway', 'flur'], position=Point2D(x=-0.5, y=3.0), yaw_deg=0.0),
    Location(names=['kitchen', 'küche'], position=Point2D(x=2.0, y=-1.0), yaw_deg=180.0),
]


class FakeNav:
    """Teleports the robot to the goal after drive_time, or aborts with the text in error."""

    def __init__(self, node):
        self.drive_time = 0.2
        self.error = ''
        self.goals = []
        self.canceled = 0
        self.position = (-1.0, 0.5)
        self.yaw = 0.0
        self.on_goal = lambda: None  # called when a goal starts
        self._node = node
        self._lock = threading.Lock()
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._map_pub = node.create_publisher(SemanticMap, '/semantic_map', qos)
        self.publish_locations(LOCATIONS)
        self._tf = TransformBroadcaster(node)
        node.create_timer(0.05, self._publish_tf)
        self._server = ActionServer(
            node, NavigateToPose, '/navigate_to_pose', self._execute,
            callback_group=ReentrantCallbackGroup(),
            cancel_callback=lambda _: CancelResponse.ACCEPT)

    def publish_locations(self, locations):
        semantic_map = SemanticMap(locations=locations)
        semantic_map.header.frame_id = 'map'
        self._map_pub.publish(semantic_map)

    def _publish_tf(self):
        transform = TransformStamped()
        transform.header.stamp = self._node.get_clock().now().to_msg()
        transform.header.frame_id = 'map'
        transform.child_frame_id = 'arips_wheel_center'
        transform.transform.translation.x, transform.transform.translation.y = self.position
        transform.transform.rotation.z = math.sin(self.yaw / 2)
        transform.transform.rotation.w = math.cos(self.yaw / 2)
        self._tf.sendTransform(transform)

    def _execute(self, goal_handle):
        pose = goal_handle.request.pose.pose
        yaw = math.degrees(2 * math.atan2(pose.orientation.z, pose.orientation.w))
        self.goals.append((pose.position.x, pose.position.y, yaw))
        self.on_goal()
        end = time.monotonic() + self.drive_time
        while time.monotonic() < end:
            if goal_handle.is_cancel_requested:
                self.canceled += 1
                goal_handle.canceled()
                return NavigateToPose.Result()
            time.sleep(0.02)
        if self.error:
            goal_handle.abort()
            return NavigateToPose.Result(error_code=9000, error_msg=self.error)
        self.position = (pose.position.x, pose.position.y)
        self.yaw = math.radians(yaw)
        goal_handle.succeed()
        return NavigateToPose.Result()


def main():
    """Run it as a node to try the agent without a robot."""
    rclpy.init()
    node = rclpy.create_node('fake_nav')
    FakeNav(node).drive_time = 6.0
    try:
        rclpy.spin(node, MultiThreadedExecutor(4))
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
