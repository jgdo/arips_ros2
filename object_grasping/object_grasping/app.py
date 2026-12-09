"""Entry point: rclpy executor in a background thread, Qt event loop in the main thread."""

import signal
import sys
import threading

import rclpy
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor

from object_grasping.pipeline import GraspPipeline
from object_grasping.ros_interface import GraspNode
from object_grasping.ui import MainWindow


def _spin(executor):
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


def main(args=None):
    rclpy.init(args=args)
    node = GraspNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=_spin, args=(executor,), daemon=True)
    spin_thread.start()

    app = QApplication(sys.argv)
    window = MainWindow(node, GraspPipeline(node))
    window.show()
    # Let Ctrl+C close the window: Python only handles signals while it runs bytecode.
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    keep_python_alive = QTimer()
    keep_python_alive.timeout.connect(lambda: None)
    keep_python_alive.start(200)
    try:
        app.exec()
    except KeyboardInterrupt:
        pass
    # The Qt loop owns the process here, so the spin thread has to be stopped explicitly.
    rclpy.try_shutdown()
    spin_thread.join(timeout=2.0)


if __name__ == '__main__':
    main()
