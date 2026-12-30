# object_grasping

Text-prompted object detection, cross-view wrist matching, 2D/3D grasp pose
estimation and interactive pick execution for ARIPS.

The package is split into independently startable ROS 2 nodes using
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
- **`skill_server`** — the same pipeline without a GUI, as actions for a language agent, see
  [Skill server](#skill-server). Run either this or `grasp_ui`, both command the same arm.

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

For real-robot operation, make sure the Kinect, rectified wrist camera,
`move_group`, TF and `xyz_stereo` (`stereo_cloud`) are running. Then start all
three nodes with one launch file (with ROS 2 and `install/setup.bash` sourced):

```bash
ros2 launch object_grasping grasp_demo.launch.py
```

Or start them in separate terminals:

```bash
# 1. Text-prompted object detection service (/detect_object)
ros2 run object_grasping detection_node

# 2. Cross-view correspondence service (/match_correspondence)
ros2 run object_grasping correspondence_node

# 3. Main UI and grasping pipeline
ros2 run object_grasping grasp_ui --ros-args -p pregrasp_offset:=0.1
```

### In Gazebo

```bash
ros2 launch arips_gazebo startup.launch.py world:=lu
# detection_node, correspondence_node, stereo_cloud, grasp_ui and show_markers.py
ros2 launch arips_gazebo grasping.launch.py
ros2 run arips_gazebo sample_grasp_poses.py          # list test poses
ros2 run arips_gazebo sample_grasp_poses.py --go 0   # teleport the robot to pose 0
```

Then click **Search view**, enter `green cube`, click **Detect** and then **1 Find table**.
Until here neither Nav2 nor MoveIt is needed.
**2 Dock pose** needs the costmap of the component `full_navigation`:

```bash
ros2 service call /component_manager/start_component \
    component_manager_msgs/srv/StartComponent "{name: full_navigation}"
```

`show_markers.py` shows the table edges and the dock pose in the Gazebo window too. **5 First
stereo pose** and **Move to pre-grasp** need MoveIt. The simulated wrist camera has the
calibration of the real one, without lens distortion. Wrist matching and stereo are tested in
simulation with the green cube on a textured table. **Pick** works there too, but the simulated
grip is weak: the cube wobbles and sometimes drops. It uses the same `pick_depth`
as the real robot (`0.02`, set in `grasping.launch.py`).

## UI workflow

1. Click **Reset arm** if the arm obstructs the Kinect view. It first
   releases (opens) the claw, then moves the arm to the reset pose. Both
   camera feeds return to live view when the reset completes.
2. For an object on a table in front of the robot, click **Search view**. It tilts the
   Kinect to 45° down, waits until it is still and returns to live view. **Detect** itself
   never tilts the Kinect.
   Optionally drag a crop rectangle on the Kinect image (helps for small
   objects), enter an object prompt (e.g. `tape`), and click **Detect**. If
   multiple instances are returned, click another mask to select it.
   Click **1 Find table** after a detection to find the table under the selected object. It
   uses the full view of the depth camera, also where the color image or the crop ends. The
   image and the markers show the edges: green is free, red is a wall or another object, or
   not fully seen; the thick line is the free edge nearest to the object. The status line
   gives the height, the visible size and the distance from the object to that edge.
   Nothing moves. If the object has moved since the detection, detect again.

   Click **2 Dock pose** to choose the robot pose at the table. It needs a map position and
   Nav2's global costmap, and also moves nothing. It takes the free edge closest to the
   object that the arm reaches and where the robot fits, and gives the reason for each edge
   it does not use. The robot faces the edge with the object in front of it, or a little beside
   it near a corner. If there is room, the object is 4.5 cm to the right of the robot's middle,
   where the arm moves more freely. There are two kinds:
   - *Dock* (blue): the object is 0.10 to 0.20 m behind the edge. The robot front goes to the edge.
   - *Stand-off* (orange): the object is closer to the edge. The robot stops with the object
     0.14 m in front of it, so a gap of at least 4 cm to the table remains.

   If the robot has moved since **1 Find table**, detect the object again.

   Click **3 Drive and dock** to drive there. **The robot moves.** It needs the arm folded (see
   **Reset arm**), and checks again that the robot has not moved and the way is free. Then it
   tilts the Kinect straight down, drives, and checks with the localization that the robot is
   in place: docked with at most 3 cm of gap and 3 deg, or with the object 0.05 to 0.20 m in front.
   The Kinect image is live during the drive. **Stop**, or closing the window, cancels the drive
   and waits until the robot stands still. After a drive the detection is no longer valid; only
   the table and the object position in the map are kept. After a stopped or failed drive,
   detect the object again.

   Click **4 Detect again** at the table. It looks from straight above for the same prompt in a
   window of 0.3 m to each side of the stored position (blue frame) and takes the closest hit. The
   status line shows how far the object is from the stored position. If it fails, click it again.
   With the arm unfolded it refuses, because the arm can hide the object; **Reset arm**
   first. Your own crop rectangle is neither used nor changed.

   Click **5 First stereo pose** to move the arm to the first of the two stereo poses above the
   object. **The arm moves**, without the wrist camera, stereo services or claw. **Move to
   pre-grasp** goes on from here or does both. MoveIt does not know the table. Click **Reset
   arm** before driving away; it opens the claw first.
3. Click **Move to pre-grasp** to capture the two `xyz_stereo` wrist views,
   match the object in the wrist image via `/match_correspondence`, predict a
   grasp and compute the 3D `/object_grasping/pick_pose`. If the requested
   pre-grasp pose is unreachable only because of its height (the
   `joint_slider` limit), it is lowered as little as possible, at most down
   to 5 cm above the object (`pregrasp_min_offset`); the UI then warns that
   the pre-grasp was lowered for this reason.
4. Optionally switch the **Grasp model** dropdown to recompute the grasp and
   pick pose on the frozen wrist image without moving the arm. The default
   **Shape contours (tool0)** model renders the mask-filtered stereo cloud as
   a top-down shape image in the `tool0` frame (right panel, with contours,
   candidates and the selected grasp inpainted). The **Contour eps** (default
   0.02), **Pixel threshold** (default 128; shape pixels below it are ignored
   for the contour: white (255) is the top of the object, black (0) is 3 cm below it
   and lower, so 128 keeps the upper 1.5 cm), **Centre cost/mm** (default 1.0 score point per mm from
   the shape's mass centre; 0 ignores that distance), and **Joint cost/deg**
   (default 0.25 score points per degree of summed revolute-joint movement)
   controls recompute the grasp in place and republish the updated
   `/object_grasping/pick_pose` without moving the arm.
5. Click **Pick** to open the claw, descend, grasp and lift, or **Release** to
   open the claw. As with the pre-grasp, if the pose above the pick pose is
   unreachable only because of its height (`joint_slider` limit), it is
   lowered as little as possible (never below the pick pose itself) and the
   lowering is reported in the status line. Click **Live view** to unfreeze
   the camera feeds.

For a one-button pick, set the prompt and optional crop, then click
**Detect and pick**. It uses the latest Kinect image and the top detection,
then moves through stereo capture, grasp pose estimation and the pick
without pausing for manual selection. The Kinect detection mask, wrist
correspondence mask, and grasp marker with pick coordinates appear as each
result becomes available. If a stage fails, the UI keeps the completed
overlays, reports the error and skips the remaining stages.

Click **Stop** to interrupt **Detect and pick**, **Move to pre-grasp**,
**Pick**, **Release**, **Reset arm**, **Search view**, and the steps 3 to 5. This skips any
remaining steps, cancels this UI's active MoveIt or navigation goal, or commands a moving claw or Kinect
to hold its measured position. The button does not stop motions started by other nodes.

## Skill server

`skill_server` offers these actions of `arips_object_grasping_msgs` as `/object_skills/<name>`:

| Name | Does |
|---|---|
| `prepare_drive` | folds the arm without opening the claw, tilts the Kinect straight down, reports whether the claw holds something |
| `tilt_kinect` | tilts the Kinect, -90 (down) to 0 deg |
| `drive_to_viewpoint` | drives to a free pose 0.7 to 1.2 m from an assumed object position that sees it and differs from the poses already tried |
| `locate_object` | detects a prompt, takes the hit closest to the expected position, finds the table below |
| `dock_at_object` | computes the dock pose for that object and drives there |
| `pick_object` | detects again from above, grasps, lifts, folds the arm and checks the claw after each step |
| `open_claw` | opens the claw, a held object drops |

- The usual order is `drive_to_viewpoint`, `tilt_kinect` (-45), `locate_object`, `dock_at_object`,
  `pick_object`, a drive, `open_claw`.
- Every skill that drives does `prepare_drive` first and does not drive if that fails. Call
  `prepare_drive` yourself before other drives. The skill server does not see them.
- Every result has `success` and a readable `message`; the feedback is the current step. A failed
  skill ends as *aborted* with a filled result, also if another skill is still running.
- Canceling a goal stops the motion. After that nothing else moves, so the arm may be unfolded.
- After a failed `pick_object` the claw is open and the arm folded, so it can be repeated. If the
  object is not where it was, or fell while folding, it has to be located again; the message says so.
- The claw holds something if it stops between `claw_hold_min` (`0.03` rad) and `claw_open` minus
  `claw_hold_open_margin` (`0.05`). `claw_hold_min` is only checked in Gazebo. If the empty real
  claw does not close that far, it has to be raised.

On the robot, with Kinect, wrist camera, wrist stereo, `move_group` and navigation running:

```bash
ros2 launch object_grasping object_skills.launch.py
```

In Gazebo, with the door open from the beginning:

```bash
GZ_IP=127.0.0.1 ros2 launch arips_gazebo startup.launch.py world:=lu door_open:=true
ros2 service call /component_manager/start_component \
    component_manager_msgs/srv/StartComponent "{name: full_navigation}"
ros2 launch arips_gazebo grasping.launch.py skills:=true
# robot into the office (or hallway), objects back on the table; fails if the door is not open
ros2 run arips_gazebo reset_fetch_test.py --pose office
ros2 action send_goal --feedback /object_skills/tilt_kinect \
    arips_object_grasping_msgs/action/TiltKinect "{tilt_deg: -45.0}"
```

## Key parameters

- `detection_node`: `service_name` (`detect_object`), `sam3_model`,
  `sam3_threshold` (`0.4`), `sam3_mask_threshold` (`0.5`), `device` (`cuda`).
- `correspondence_node`: `service_name` (`match_correspondence`), `ccmp_path`,
  `ccmp_ttt_iters` (`0`; test-time training, about 0.3 s per iteration on an
  RTX 3090 — 6 iterations take about 2 s per match, versus about 0.1 s
  without), `ccmp_mask_threshold` (`0.5`), `device` (`cuda`).
- `grasp_ui`: `detect_object_service` (`/detect_object`),
  `match_correspondence_service` (`/match_correspondence`), `grasp_model`
  (  `shape_contours`; also `shape_image_size`, `shape_max_opening`,
  `shape_contour_epsilon` (`0.02`), `shape_height_range` (`0.03` m,
  height from white to black), `shape_pixel_threshold` (`128`),
  `shape_close_iterations` (`2`; 3x3 morphological closings of the contour
  mask, closing sparse-cloud gaps on small objects, `0` disables),
  `shape_center_weight` (`1.0`), `shape_joint_weight` (`0.25`)),
  `pregrasp_offset` (`0.10`),
  `pregrasp_min_offset` (`0.05`), `pregrasp_yaw`,
  `search_tilt` (`-0.785`, Kinect tilt of **Search view** in rad),
  `stereo_offset`, `claw_open`, `claw_closed`,
  `pick_approach` (`0.03`) and `pick_depth` (`0.02`; tool height in m above and below the pick
  pose), and camera/MoveIt topic names.
  **1 Find table** reads the depth camera's own view: `table_source` is `cloud` (default;
  organized cloud on `table_cloud_topic`, `/kinect/points2`) or `depth` (undistorted depth
  image on `table_depth_topic` with `table_info_topic`, used in Gazebo). The edges are
  published on `~/table_markers` in `base_link`.
  **2 Dock pose** uses `dock_min_edge_distance` (`0.10`), `standoff_object_distance` (`0.14`),
  `max_edge_distance` (`0.20`), `object_lateral_offset` (`-0.045`, wanted y of the object in
  `base_link`), `footprint` (as in `nav2.yaml`), `map_frame`, `costmap_service`
  and `costmap_footprint_topic`. A larger change of the map pose than `max_moved_distance`
  (`0.02`) or `max_moved_angle` (2 deg) counts as moved. **3 Drive and dock** uses
  `navigate_action`, `dock_behavior_tree` (`NavigateAndDock`; a stand-off uses the default tree),
  `drive_timeout_s` (`180`), `docked_tilt` (-90 deg) and `folded_tolerance` (`0.1` rad). The result is on `~/dock_pose`, the pose
  of `arips_wheel_center` in the map, and in `~/table_markers`. **4 Detect again** uses
  `redetect_window` (`0.30` m to each side).

## Tests

From the workspace root with ROS 2 and `install/setup.bash` sourced:

```bash
ROS_DOMAIN_ID=42 python3 -m pytest src/arips_ros2/object_grasping/test
```
