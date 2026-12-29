# ROS 2 motion stereo point clouds with XYZ baselines

`xyz_stereo` turns two views from a **single calibrated, moving camera** into
a colored `sensor_msgs/msg/PointCloud2` (`x`, `y`, `z` and packed `rgb`,
colors taken from the first image). The two views are captured on demand at
different camera positions. The cloud is in meters, in the camera's optical
frame (`+x` right, `+y` down, `+z` forward) **at the second capture**, stamped
with the second image's acquisition time.

## Workflow

1. Move the camera to the first pose and call `trigger_first`
   (`std_srvs/srv/Empty`). The node waits for an image with an acquisition
   stamp at or after the start of the service callback, then stores it with
   `CameraInfo` and the camera pose in `base_frame` (TF at the image stamp).
   On success it clears any stored second image before returning.
2. Move the camera and call `trigger_second`. The node stores the second view
   the same way, computes stereo correspondence against the first view and
   publishes the cloud before returning. Calling `trigger_second` again re-uses
   the same first view.

The node stays subscribed between calls. Image stamps must use the same time
base as the node's ROS clock. If no qualifying image or `CameraInfo` arrives
within `image_timeout`, the trigger returns without capturing a view. Check
the node log for failures: `std_srvs/srv/Empty` cannot report them to the caller.

The relative camera pose (rotation and translation) comes from TF. Because arm
TF is rarely exact to the pixel, the pose is corrected from the images before
depth is computed, see [How it works](#how-it-works). Only the baseline
*length* is taken from TF as is: it sets the metric scale of the cloud, so
prefer camera moves of 3-5 cm over shorter ones (1 mm of TF error on a 12 mm
move is an 8 % depth error).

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

## Record scene pairs

With the wrist camera and robot TF running, stop `stereo_cloud` so only the
recorder answers the two trigger services. From the workspace root with ROS
Lyrical sourced, on the same ROS domain as the robot:

```bash
python3 src/arips_ros2/xyz_stereo/record_pairs.py
```

In another sourced terminal, call `/trigger_first` as shown above, move the
wrist yourself, then call `/trigger_second`. Start each new pair with
`/trigger_first`. The recorder does not move the robot or publish a cloud.
Each `Saved pair` log names a new directory under `xyz_stereo_recording/scene_pairs`
(override with `--ros-args -p output_dir:=/path/to/recordings`). It contains
`first.png`, `second.png` and matching JSON files with the acquisition stamp,
`CameraInfo` and the camera pose in `base_link` at the image stamp. Check the
recorder log for failures: `std_srvs/srv/Empty` cannot report them to the caller.

## Parameters

- `image`, `camera_info`: input topics (defaults `image_raw`, `camera_info`).
- `base_frame`: frame the camera poses are looked up in (default `base_link`).
- `cloud_topic`: output topic (default `points`).
- `image_timeout`: seconds to wait for a fresh image and `CameraInfo` (default 2.0).
- `tf_timeout`: seconds to wait for the camera pose at the image stamp (default 1.0).
- `rectified`: input images are undistorted, see above (default `true`).
- `method`: `s2m2` (default), `raft`, `sgbm` or `flow`, see below. If the
  learned models cannot be loaded, the node warns and uses `sgbm`.
- `s2m2_root`: S2M2 checkout with weights (default `~/.cache/xyz_stereo/s2m2`).
- `s2m2` only: `stereo_size` (default `[960, 608]`, multiples of 32) is the
  width and height of the rectified images the network sees. Runtime grows
  with their area; precision mostly with the width. `[768, 480]` is about a
  third faster, `[1184, 704]` a little more precise on small objects.
- `s2m2` only: `tensorrt` (default `true`) runs the network as a TensorRT
  engine if TensorRT is installed, see below.
- `refine_pose` (default `true`): correct the TF pose from image matches.
- `s2m2`, `sgbm`: `blackout` (default `true`) paints camera-fixed parts black
  before matching. They are removed from the cloud either way. Keep it on for the
  real wrist camera: without it, 1 of 5 recorded pairs failed. The simulation
  turns it off, because its plain gripper is recognized only in part, which gave a
  flat object or a far-away cloud in 3 of 14 pairs, and none without blackout.
- `max_depth` defaults to 30.0 meters along the first camera's optical Z axis.
- `raft`, `flow`: `min_parallax_deg` (default 0.5) drops points whose two
  viewing rays are nearly parallel, e.g. near the epipole.
- `flow_consistency_px` (default 1.0) is the allowed forward-backward flow
  mismatch of a match.
- `sgbm` only: `num_disparities` (default 256, positive multiple of 16) and
  `block_size` (default 5).

## How it works

Every method starts with dense optical flow between the two views (RAFT for
`s2m2` and `raft`, OpenCV DIS for `sgbm` and `flow`). The matches serve two
purposes:

- **Pose correction.** Rotation and baseline direction are adjusted so the
  matches satisfy the epipolar constraint (robust least squares with a weak
  prior on the TF pose). The rotation about the image axis perpendicular to
  the baseline is the exception: it moves matches along their epipolar lines,
  so the images barely observe it, yet it shifts every disparity and with it
  the depth scale. It is held close to TF (0.05 deg), which keeps the table
  height of repeated pairs within about a millimetre instead of up to a
  centimetre. The log reports the remaining median epipolar residual; around
  0.2-0.3 px is good, well above 1 px means the views could not be matched.
- **Camera-fixed parts.** Pixels that do not move in the image although the
  camera moved belong to something mounted on the camera, such as the gripper,
  and are removed from the cloud.

Depth then comes from one of:

- `s2m2` (default, GPU): both views are rectified with the corrected pose and
  matched by the [S2M2](https://github.com/junhong-3dv/s2m2) stereo network
  (S variant, 26 M parameters). Dense on low-texture objects, sharp at object
  edges and insensitive to shadows that move with the arm. The rectified
  images are stretched to fill `stereo_size`, and camera-fixed parts are
  blacked out in them, because they contradict the scene's geometry and
  mislead the network. About 0.13 s per 640x480 pair on an RTX 3090 with
  TensorRT and 0.17 s without; the log reports the time of every cloud.
- `raft` (GPU): triangulates the RAFT flow (5 M parameters, bundled with
  torchvision). Works for any motion, but is smoother and has more holes at
  thin structures.
- `sgbm` (CPU): OpenCV semi-global matching on the rectified views. Accurate
  where it matches, but leaves holes on low-texture surfaces and in shadows.
- `flow` (CPU): triangulates DIS flow, pre-warped with the dominant scene
  plane. Sparsest, but needs neither rectification nor a GPU.

Rectification needs the camera to move mostly sideways (less than 50 degrees
off). For motion along the viewing direction, e.g. a downward-looking camera
on a vertical slider, `s2m2` falls back to `raft` and `sgbm` to `flow`, with a
warning. Points are reconstructed in the first optical frame and transformed
into the second one with the corrected pose.

### Installing the learned models

`s2m2` and `raft` need PyTorch and torchvision with CUDA; RAFT weights are
downloaded by torchvision on first use. S2M2 code and weights are licensed CC BY-NC 4.0
(non-commercial) and are fetched separately:

```bash
git clone https://github.com/junhong-3dv/s2m2 ~/.cache/xyz_stereo/s2m2
mkdir -p ~/.cache/xyz_stereo/s2m2/weights/pretrain_weights
curl -L -o ~/.cache/xyz_stereo/s2m2/weights/pretrain_weights/CH128NTR1.pth \
  https://huggingface.co/minimok/s2m2/resolve/main/CH128NTR1.pth
```

Optionally install TensorRT, which runs S2M2 about twice as fast as PyTorch
(pick the package matching PyTorch's CUDA version, `tensorrt-cu12` or
`tensorrt-cu13`):

```bash
pip install tensorrt-cu13 onnx onnxscript
```

The node then builds an engine for the configured `stereo_size` at startup.
This takes a few minutes, once per `stereo_size`, GPU model and TensorRT
version; engines (about 0.8 GB each) are kept in `<s2m2_root>/engines`. If TensorRT is missing or
the build fails, the node logs a warning and runs S2M2 in PyTorch.

## Tests

Run `python3 -m pytest` from this package directory with NumPy, SciPy, OpenCV
and pytest installed. The classical reconstruction tests need neither ROS
nor PyTorch. With ROS 2 Lyrical sourced, the suite also tests the trigger
services on isolated ROS domain 42.
