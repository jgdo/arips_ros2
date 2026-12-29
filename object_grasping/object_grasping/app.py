"""Entry point: rclpy executor in a background thread, Qt event loop in the main thread."""

import signal
import sys
import threading

import rclpy
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.signals import SignalHandlerOptions

from object_grasping.pipeline import GraspPipeline
from object_grasping.ros_interface import GraspNode
from object_grasping.ui import MainWindow


def _spin(executor):
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


def main(args=None):
    # ROS must still work after a signal, to stop a motion
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = GraspNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=_spin, args=(executor,), daemon=True)
    spin_thread.start()

    app = QApplication(sys.argv)
    window = MainWindow(node, GraspPipeline(node))
    window.show()
    # Let Ctrl+C close the window: Python only handles signals while it runs bytecode.
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: app.quit())
    keep_python_alive = QTimer()
    keep_python_alive.timeout.connect(lambda: None)
    keep_python_alive.start(200)
    try:
        app.exec()
    except KeyboardInterrupt:
        pass
    if not window.worker.shutdown():
        node.get_logger().error('Closed without a confirmed stop of the running motion')
    # The Qt loop owns the process here, so the spin thread has to be stopped explicitly.
    rclpy.try_shutdown()
    spin_thread.join(timeout=2.0)


if __name__ == '__main__':
    main()
