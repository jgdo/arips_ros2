# ROS 2 motion stereo point clouds with XYZ baselines

`xyz_stereo` turns two views from a **single calibrated, moving camera** into
a colored `sensor_msgs/msg/PointCloud2` (`x`, `y`, `z` and packed `rgb`,
colors taken from the first image). The two views are captured on demand at
different camera positions. The cloud is in meters, in the camera's optical
frame (`+x` right, `+y` down, `+z` forward) **at the second capture**, stamped
with the second image's acquisition time.

## Workflow

1. Move the camera to the first pose and call `trigger_first`
   (`std_srvs/srv/Empty`). The node stores the latest received image, its
   `CameraInfo` and the camera pose in `base_frame` (TF looked up at the image
   stamp). This also clears any stored second image.
2. Move the camera and call `trigger_second`. The node stores the second view
   the same way, computes stereo correspondence against the first view and
   publishes the cloud. Calling `trigger_second` again re-uses the same first
   view.

The baseline is the relative translation between both camera poses, expressed
in the second camera's coordinates. Orientation changes between captures are
ignored (the relative rotation is assumed to be identity), so keep the camera
orientation fixed while moving it.

## Requirements

- Publish `Image` and `CameraInfo` with matching optical frame IDs and
  acquisition stamps, full-frame and unbinned. With `rectified:=true` (default,
  e.g. `image_rect`) the intrinsics are taken from `CameraInfo.P` with zero
  distortion. With `rectified:=false` (raw images) `K` and `D` (`plumb_bob` or
  `rational_polynomial`) are used.
- The image `frame_id` must be an optical frame and TF must connect it to
  `base_frame` at the image stamps.

## Build and run

From the workspace root, with ROS 2 sourced:

```bash
colcon build --packages-select xyz_stereo
source install/setup.bash
ros2 run xyz_stereo stereo_cloud --ros-args \
  -p image:=/wrist_cam/image_rect -p camera_info:=/wrist_cam/camera_info \
  -p base_frame:=base_link -p cloud_topic:=/stereo/points
ros2 service call /trigger_first std_srvs/srv/Empty
# move the camera
ros2 service call /trigger_second std_srvs/srv/Empty
```

In RViz, add a **PointCloud2** display for `/stereo/points` with **Best Effort**
reliability. Subscriptions use sensor-data QoS.

## Parameters

- `image`, `camera_info`: input topics (defaults `image_raw`, `camera_info`).
- `base_frame`: frame the camera poses are looked up in (default `base_link`).
- `cloud_topic`: output topic (default `points`).
- `tf_timeout`: seconds to wait for the camera pose at the image stamp (default 0.5).
- `rectified`: input images are undistorted, see above (default `true`).
- `method`: `flow` (default) or `sgbm`, see below.
- `max_depth` defaults to 30.0 meters along the first camera's optical Z axis.
- `flow` only: `min_parallax_deg` (default 1.0) drops points whose two viewing
  rays are nearly parallel, e.g. near the epipole; `flow_consistency_px`
  (default 1.0) is the allowed forward-backward flow mismatch.
- `sgbm` only: `num_disparities` (default 64, positive multiple of 16),
  `block_size` (default 5) and `rectification_alpha` (default `0.0`).

## How it works

`flow` (default) computes dense DIS optical flow in both directions, keeps
forward-backward consistent pixels and triangulates them with `R = I` and the
relative translation `T`. The second image is first pre-warped with the
homography of the dominant scene plane (RANSAC-fitted to a first pass), so the
flow only has to recover residual parallax. This works for motion along the
viewing direction, e.g. a downward-looking wrist camera moved by a vertical
slider. Very large image motion (roughly more than a third of the image width)
or textureless regions give no points.

`sgbm` uses OpenCV's `stereoRectify` with `R = I` and `T` to line up
corresponding pixels on rows or columns and runs `StereoSGBM`. It is denser for
sideways motion but fails with "No valid matching ROI" when the motion is
mostly along the viewing direction, because the epipole is inside the image.

Both reconstruct in the first optical frame and shift points by `T` into the
second optical frame.

## Tests

Run `python3 -m pytest` from this package directory with NumPy, OpenCV, and
pytest installed. These tests cover the reconstruction and do not require ROS.
