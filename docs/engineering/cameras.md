# Kinect and wrist cameras

- [Kinect launch](../../arips_launch/launch/kinect.launch.py) starts the driver
  directly under `/kinect`. Including the upstream driver launch would also
  start Kinect-only state publishers that conflict with ARIPS robot state.
  The driver publishes the sensor transforms from `camera_base`. Color and
  depth topics are namespaced; `/tf` remains global. The depth engine needs
  an OpenGL context; when launching remotely, check access to the local
  graphical session if the driver cannot start it.
- The [Kinect point-cloud pipeline](../../arips_launch/launch/pcl_filter.launch.py)
  runs VoxelGrid, RadiusOutlierRemoval, then StatisticalOutlierRemoval.
  Keep VoxelGrid first: the organized input can contain missing-depth NaNs
  that cause PCL's organized radius search to abort. It converts the cloud
  to finite, unorganized points before neighbor searches.
- [Wrist camera launch](../../arips_launch/launch/wrist_cam.launch.py) uses the
  `wrist_cam_link` optical frame. `image_proc` rectifies `/wrist_cam/image_raw`
  using `/wrist_cam/camera_info` to produce `/wrist_cam/image_rect`.
  With the ARIPS-compatible `usb_cam` driver, `mjpeg` (alias `raw_mjpeg`)
  preserves the V4L2 JPEG payload on `image_raw/compressed`. Compressed or
  camera-info subscribers alone should not trigger raw decoding. Check frame
  length using the actual used byte count, not the capture buffer capacity.
  `mjpeg2rgb` is the eager decode path, not the passthrough mode.
