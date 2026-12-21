"""Delay Stage velocity and segment commands by 50 ms from receipt."""

from collections import deque

from arips_base_msgs.msg import GeoSegment
from geometry_msgs.msg import TwistStamped
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.node import Node


class CmdVelDelay(Node):

    def __init__(self):
        super().__init__('cmd_vel_delay')
        # Keep the transport delay independent of simulation speed.
        self._steady = Clock(clock_type=ClockType.STEADY_TIME)
        self._delay = Duration(nanoseconds=50_000_000)
        self._pending = deque()
        self._output = self.create_publisher(TwistStamped, '/stage/cmd_vel_raw', 100)
        self._segments = self.create_publisher(GeoSegment, '/stage/gseg_raw', 100)
        self.create_subscription(GeoSegment, '/gseg', self._enqueue, 100)
        self.create_subscription(TwistStamped, '/cmd_vel', self._enqueue, 100)
        self._timer = self.create_timer(
            0.001, self._publish_due, clock=self._steady, autostart=False)

    def _enqueue(self, msg: TwistStamped | GeoSegment) -> None:
        self._pending.append((self._steady.now() + self._delay, msg))
        if len(self._pending) == 1:
            self._timer.reset()

    def _publish_due(self) -> None:
        now = self._steady.now()
        while self._pending and self._pending[0][0] <= now:
            _, msg = self._pending.popleft()
            publisher = self._segments if isinstance(msg, GeoSegment) else self._output
            publisher.publish(msg)
        if not self._pending:
            self._timer.cancel()


def main(args=None):
    rclpy.init(args=args)
    node = CmdVelDelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
