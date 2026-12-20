# ROS 2 Lyrical development

- Source `/opt/ros/lyrical/setup.bash` before the workspace's
  `install/setup.bash`. Use the Python minor version that ROS was built for
  (3.14 for the Lyrical binary installation). For an ML virtual environment
  that also imports ROS and system packages, use `--system-site-packages`.
  The interpreter used to build Python packages can be embedded in their
  installed entry points; inspect the shebang if imports work interactively
  but fail under `ros2 run`.
- Run `colcon build` from the workspace root. Use
  `ros2 launch <package> <file> --show-args` to inspect arguments without
  starting nodes. Resolve cross-package launch includes through
  `FindPackageShare`. With `--symlink-install`, check where the installed file
  resolves before assuming a source edit is picked up; for example, rebuild
  `arips_web_dashboard` to refresh served web assets.
  When moving an `ament_python` data file between packages, a dangling symlink
  under `build/<package>/` can still match a `setup.py` glob and break the next
  build. Remove the dangling links for the moved file from the build and
  install directories, then rebuild the affected packages.
- In `rclpy`, `Node.clients` is read-only and `Future.cancelled()` should be
  checked separately from `done()`. Assign Python floats to quaternion fields.
  A blocking TF lookup inside a callback can starve the same executor that
  receives `/tf`. Where blocking is unavoidable, a
  `TransformListener(buffer, None, spin_thread=True)` can receive transforms
  independently. A new listener also cannot look up historical transforms it
  has not received.
- For Python `CompressedImage.data`, use `np.frombuffer` before decoding with
  OpenCV. In Lyrical C++, wrap the ROS buffer in a one-row `CV_8UC1` `cv::Mat`
  using its data pointer and byte count; keep the message alive during
  `cv::imdecode`. The wrapper avoids copying the compressed input.
- For tall point matrices, use `np.linalg.svd(..., full_matrices=False)` when
  only the reduced factors are needed; the default can allocate a square
  matrix with one row per point. If stereo suddenly produces no valid points
  on Python 3.14, check for NumPy 2.2.6 shadowing a compatible system version:
  unexpected input mutation in array operations was observed with that
  combination. Avoid naming an ML utility `profile.py`; a local copy can
  shadow the standard library module imported by `cProfile`.
