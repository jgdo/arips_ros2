# Kinect and wrist cameras

- [Kinect launch](../../arips_launch/launch/kinect.launch.py) starts the driver
  directly under `/kinect`. Including the upstream driver launch would also
  start Kinect-only state publishers that conflict with ARIPS robot state.
  The driver publishes the sensor transforms from `camera_base`. Color and
  depth topics are namespaced; `/tf` remains global. The depth engine needs
  an OpenGL context; when launching remotely, check access to the local
  graphical session if the driver cannot start it.
- The [Kinect point-cloud pipeline](../../arips_launch/launch/pcl_filter.launch.py)
  runs a single [ground filter](../../arips_kinect_filter/src/ground_filter.cpp)
  on `/kinect/points2` in `depth_camera_link`, throttled by `frame_stride`
  (default `2`, processing every second frame). Its [grid filter](../../arips_kinect_filter/src/cloud_filter.hpp)
  reads organized clouds with a configurable 2D stride (`input_stride: 2`) into
  a fixed-bounds 3 cm voxel grid, skipping missing depth and out-of-range points,
  and rejects sparse voxels using a 3×3×3 voxel occupancy check
  (`min_neighbor_voxels: 4`) instead of k-NN radius/statistical searches.
  Ground plane estimation warm-starts covariance refinement from the previous
  frame and falls back to PCL RANSAC only on startup or when refinement fails.
  The uncorrected cloud is published on `/kinect/points2_filtered` when
  subscribed, even if TF or floor fitting fails. Build with Release (the package
  default) and use `profile:=true` for per-stage milliseconds, including TF wait.
- The filter transforms the local
  [Nav2 footprint](../../arips_launch/params/nav2.yaml) from `robot_base_frame`
  into `base_link` and masks the full vertical column with a 2 cm margin
  before fitting and again after correction. The margin applies to the raw
  polygon, independently of costmap padding.
  On a valid fit it publishes `base_link` → `depth_camera_link_corrected`
  and `/kinect/points2_corrected` in `base_link` at the input stamp.
  The floor remains in the cloud. Missing TF or insufficient floor support
  skips that frame; the original camera TF and filtered topic are unchanged.
  For replay, launch `ros2 launch arips_launch pcl_filter.launch.py` first,
  then play `/kinect/points2`, `/tf_static` and `/tf`. Compare the same
  near-floor points before and after correction, checking that camera x, y
  and yaw stay fixed and no corrected points enter the padded footprint.
- [Wrist camera launch](../../arips_launch/launch/wrist_cam.launch.py) uses the
  `wrist_cam_link` optical frame. `image_proc` rectifies `/wrist_cam/image_raw`
  using `/wrist_cam/camera_info` to produce `/wrist_cam/image_rect`.
  With the ARIPS-compatible `usb_cam` driver, `mjpeg` (alias `raw_mjpeg`)
  preserves the V4L2 JPEG payload on `image_raw/compressed`. Compressed or
  camera-info subscribers alone should not trigger raw decoding. Check frame
  length using the actual used byte count, not the capture buffer capacity.
  `mjpeg2rgb` is the eager decode path, not the passthrough mode.
