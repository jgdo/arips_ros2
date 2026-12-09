# object_grasping

Text-prompted object detection, cross-view wrist matching, 2D/3D grasp pose
estimation and interactive pick execution for ARIPS.

The package is split into three independently startable ROS 2 nodes using
service definitions from `arips_object_grasping_msgs`:

- **`detection_node`** — runs SAM3-LiteText and provides the `/detect_object`
  service (`arips_object_grasping_msgs/srv/DetectObject`): takes an RGB image
  and a text prompt, and returns detected object masks, bounding boxes and
  scores.
- **`correspondence_node`** — runs CCMP and provides the
  `/match_correspondence` service
  (`arips_object_grasping_msgs/srv/MatchCorrespondence`): takes a source image,
  source mask and target image, and returns the matched mask and visibility in
  the target image.
- **`grasp_ui`** — PyQt6 GUI and robot pipeline: shows live Kinect and wrist
  camera feeds, calls `/detect_object` and `/match_correspondence`, projects
  masks to 3D with Kinect depth / `xyz_stereo`, runs 2D grasp detection
  (GR-ConvNet or GraspCNN), publishes target poses for RViz, and executes
  MoveIt pre-grasp, pick, release and reset arm moves.

## Setup and build

Install Python ML dependencies and download the model weights (SAM3-LiteText,
CCMP, GR-ConvNet, GraspCNN) once on the machine running the models:

```bash
src/arips_ros2/object_grasping/scripts/setup_models.sh
```

Build from the workspace root (`/home/rosuser/colcon_ws`) with ROS 2 sourced:

```bash
source /opt/ros/lyrical/setup.bash
colcon build --packages-select arips_object_grasping_msgs object_grasping
source install/setup.bash
```

## Running

Start the three nodes in separate terminals (with ROS 2 and `install/setup.bash`
sourced). For real-robot operation, make sure the Kinect, rectified wrist
camera, `move_group`, TF and `xyz_stereo` (`stereo_cloud`) are running.

```bash
# 1. Text-prompted object detection service (/detect_object)
ros2 run object_grasping detection_node

# 2. Cross-view correspondence service (/match_correspondence)
ros2 run object_grasping correspondence_node --ros-args -p ccmp_ttt_iters:=6

# 3. Main UI and grasping pipeline
ros2 run object_grasping grasp_ui --ros-args -p pregrasp_offset:=0.1
```

## UI workflow

1. Click **Reset arm** if the arm obstructs the Kinect view. Both camera feeds
   return to live view when the reset completes.
2. Optionally drag a crop rectangle on the Kinect image (helps for small
   objects), enter an object prompt (e.g. `tape`), and click **Detect**. If
   multiple instances are returned, click another mask to select it.
3. Click **Move to pre-grasp** to capture the two `xyz_stereo` wrist views,
   match the object in the wrist image via `/match_correspondence`, predict a
   2D grasp rectangle and compute the 3D `/object_grasping/pick_pose`.
4. Optionally switch the **Grasp model** dropdown to recompute the grasp and
   pick pose on the frozen wrist image without moving the arm.
5. Click **Pick** to open the claw, descend, grasp and lift, or **Release** to
   open the claw. Click **Live view** to unfreeze the camera feeds.

For a one-button pick, set the prompt and optional crop, then click
**Detect and pick**. It uses the latest Kinect image and the top detection,
then moves through stereo capture, grasp pose estimation and the pick
without pausing for manual selection. The Kinect detection mask, wrist
correspondence mask, and grasp marker with pick coordinates appear as each
result becomes available. If a stage fails, the UI keeps the completed
overlays, reports the error and skips the remaining stages.

Click **Stop** to interrupt **Detect and pick**, **Move to pre-grasp**,
**Pick**, **Release**, or **Reset arm**. This skips any remaining steps,
cancels this UI's active MoveIt goal, or commands a moving claw to hold its
measured position. The button does not stop motions started by other nodes.

## Key parameters

- `detection_node`: `service_name` (`detect_object`), `sam3_model`,
  `sam3_threshold` (`0.4`), `sam3_mask_threshold` (`0.5`), `device` (`cuda`).
- `correspondence_node`: `service_name` (`match_correspondence`), `ccmp_path`,
  `ccmp_ttt_iters` (`0`), `ccmp_mask_threshold` (`0.5`), `device` (`cuda`).
- `grasp_ui`: `detect_object_service` (`/detect_object`),
  `match_correspondence_service` (`/match_correspondence`), `grasp_model`
  (`grconvnet_cornell`), `pregrasp_offset` (`0.10`), `pregrasp_yaw`,
  `stereo_offset`, `claw_open`, `claw_closed`, and camera/MoveIt topic names.

## Tests

From the workspace root with ROS 2 and `install/setup.bash` sourced:

```bash
ROS_DOMAIN_ID=42 python3 -m pytest src/arips_ros2/object_grasping/test
```
