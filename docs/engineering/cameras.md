# Kinect and wrist cameras

- [Kinect launch](../../arips_launch/launch/kinect.launch.py) starts the driver
  directly under `/kinect`. Including the upstream driver launch would also
  start Kinect-only state publishers that conflict with ARIPS robot state.
  The driver publishes the sensor transforms from `camera_base`. Color and
  depth topics are namespaced; `/tf` remains global. The depth engine needs
  an OpenGL context; when launching remotely, check access to the local
  graphical session if the driver cannot start it.
- After the base power is switched on, the Kinect often connects on the USB 2
  side of its hub only (`lsusb` lists `045e:097b` but not `045e:097a`), and the
  driver cannot start. Replugging the cable helps. The Kinect launch first runs
  [reset_kinect_usb](../../arips_launch/scripts/reset_kinect_usb): it waits for
  USB 3, tries switching the Kinect's hub port off and on, and shuts the
  launch down with a message if the cameras are still not on USB 3.
- No software reset recovered the Kinect from that state on the GL3523 hub
  (`05e3:0610`/`05e3:0620`): `usbreset` of the Kinect, the hub port off for up to
  12 s in any order, a USB 3 warm reset of the port, resetting the USB 3 side
  of the hub, and cycling its uplink. The hub port stays in `RxDetect`, so the hub
  is ready but the Kinect does not offer USB 3. The hub reports per-port
  power switching, but probably does not cut the 5 V. The firmware tool's
  reset cannot reach the Kinect over USB 2. The USB 2 side of the hub was not
  reset, because the arm servo adapter and the wrist camera are on it.
- With a hub that does cut the 5 V per port, the script should work: adapt the USB ids in
  the [udev rule](../../arips_launch/udev/99-kinect-usb-reset.rules), copy it to
  `/etc/udev/rules.d/` on the robot (user in group `plugdev`), run
  `sudo udevadm control --reload`, then switch the base power off and on.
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
  into `base_link` and masks the full vertical column with a 4 cm margin
  before fitting and again after correction. The margin applies to the raw
  polygon, independently of costmap padding.
  On a valid fit it publishes `base_link` → `depth_camera_link_corrected`
  and `/kinect/points2_corrected` in `base_link` at the input stamp.
  The floor remains in the cloud; points above `max_height` (1.2 m, corrected
  z) are removed from the corrected cloud only. Missing TF or insufficient floor support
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
