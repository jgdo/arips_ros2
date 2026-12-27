# Navigation and odometry

- The differential-drive base takes `geometry_msgs/msg/TwistStamped` on
  `/cmd_vel`. Use `arips_wheel_center` for the navigation base frame and `map`
  for the global frame.
- [Lidar launch](../../arips_launch/launch/lidar.launch.py) supports
  `enable_csm:=false` to skip the scan matcher without disabling the lidar
  driver or static laser transform. CSM publishes `/csm_odom`; the current
  hardware launch disables CSM's TF output and
  [odometry fusion](../../arips_launch/launch/odom_fusion.launch.py) can publish
  the fused `/odom` and odometry TF. Nav2 uses `/odom`. Check the launch flags
  before assuming which node owns `odom` → `arips_wheel_center`.
- [Trajectory comparison](../../arips_scripts/README.md#compare-driven-and-commanded-trajectories)
  overlays `/wheel_odom` and a planar integration of `/cmd_vel` in RViz.
- [Stage simulation](../../arips_stage/README.md) loads the `map_tuning`
  occupancy grid as the Stage floorplan, so world coordinates match the map
  frame. Stage's `localization "odom"` drifts `/odom` and
  `odom` → `arips_wheel_center`. `stage_ros2` publishes the true pose on
  `/ground_truth` (not the ROS 1 name `base_pose_ground_truth`).
  `ground_truth_localizer` broadcasts `map` → `odom` from that pose and
  `/odom`. Keep the floorplan pose `z` at 0: bitmap walls occupy
  `[pose.z, pose.z + size.z]`, and the simulated laser is at z = 0.001 m.
  The robot sets `stack_children 0`, and the local `stage_ros2` ranger TF
  uses the ranger pose z so `arips_wheel_center` → `laser` stays at z = 0.001.
  Headless `stage_ros2` must pace updates to `sim_interval`; `World::Run()`
  otherwise advances the clock hundreds of times faster than wall time.
- [SmacPlannerLattice](../../arips_launch/params/nav2.yaml) reads the padded
  polygon from the global costmap in `arips_wheel_center`. Match the lattice
  grid resolution to the map because the static layer resizes the global
  costmap to the incoming map. The differential-drive primitives include
  in-place rotations. Reverse expansion lets the planner generate reverse
  segments.
- [FollowPath](../../arips_launch/params/nav2.yaml) runs differential-drive
  MPPI. The linear and angular command delays are in seconds. At 20 Hz the
  configured 50 ms delay is one prediction step. Keep path orientations and
  co-located poses when supplying in-place turns. Lyrical's feasible handler
  splits the path **before** a rotation. With just one yaw change the next
  segment can include the outgoing drive immediately. The
  [ARIPS handler](../../arips_launch/src/rotation_path_handler.cpp) holds the
  exit pose until the same position and heading tolerances used for reversals
  are met. MPPI can still make small position corrections during a turn.
  To check this after a Nav2 upgrade, simulate a straight drive from (0, 0)
  to (0.4, 0), reverse to (0.2, 0) at yaw zero, repeat (0.2, 0) at yaw π/2,
  then drive to (0.2, 0.3). Verify the robot turns at the pivot before
  driving along +Y. Repeat with intermediate headings at the pivot.
  On tight lattice arcs, check `/cmd_vel_nav` before changing the progress
  timeout. With a 0.64 rad heading change over 7 cm, weighting the combined
  position and yaw error in PathAlignCritic at 20 produced near-zero
  commands and error 105 in Stage. Position-only alignment allowed shortcuts
  on 50 cm diameter semicircles. The [tracking critic](../../arips_launch/src/lattice_tracking_critic.cpp)
  projects predicted poses onto the local polyline, interpolates the supplied
  yaw along the shortest angular interval and weights distance and heading
  separately through the final approach. A zero-length pivot still uses
  the goal critics. After building and sourcing the overlay, run
  `ROS_DOMAIN_ID=42 python3 src/arips_ros2/arips_launch/test/check_controller_turn.py`
  from the workspace with the domain idle. This free-space replay measures
  radial and tangent errors throughout a delayed 180° turn. Compare tracking
  against the returned path endpoint because the lattice planner can
  terminate at a nearby grid pose.
  The YAML retains the original RPP and feasible handler blocks together
  with instructions for restoring both under the existing behavior tree IDs.
- The ARIPS [generator settings](../../arips_launch/config/smac_lattice/config.json)
  and [generated primitives](../../arips_launch/config/smac_lattice/primitives.json)
  are installed in `arips_launch`. To regenerate them, use the
  [Nav2 1.5.3 lattice generator](https://github.com/ros-navigation/navigation2/tree/1.5.3/nav2_smac_planner/lattice_primitives)
  with its listed Python dependencies. In the generator checkout, change
  `wave_front_cur_pos = wave_front_start_pos` in `lattice_generator.py` to
  `wave_front_cur_pos = max(1, wave_front_start_pos)`. With the ARIPS settings,
  the initial wavefront rounds to zero cells, and the zero-length candidate
  crashes the generator. The one-cell minimum skips that candidate. Set
  `PYTHONPATH` to the Nav2 checkout root and run
  `python3 -m nav2_smac_planner.lattice_primitives.generate_motion_primitives`
  with `--config` pointing to the settings file, `--output` to the primitives
  file, and `--visualizations` to a scratch directory.
  Run the [curvature postprocessor](../../arips_launch/scripts/weight_lattice_primitives.py)
  after regenerating the primitives. It keeps the original tight turns and
  rotations, adds circular arcs ending on grid cells, and charges moving arcs
  by arc length divided by the turning radius raised to
  `--curvature-radius-exponent`, which defaults to 2 (integrated squared
  curvature).
  Straight tails cannot dilute the cost of a sharp corner. The configured
  lattice search disables analytic expansion because a direct Reeds-Shepp
  connection can bypass those costs for an entire short U-turn. This increases
  search work. The larger approach iteration budget helps the planner reach
  the requested heading before accepting a nearby pose in a narrow aisle.

  Stock Lyrical Smac ignores `extra_cost` in lattice JSON. The local
  [Nav2 patch](../../patches/nav2-1.5.3-lattice-extra-cost.patch) exports the
  weighted plugin name, applies traversal penalties from the first move, and
  checks each incoming primitive for collision and cost. Two arcs reaching
  the same grid pose can sweep different cells.

  A tolerance fallback can backtrace a node still in the A* queue. Neighbor
  evaluation temporarily overwrites its pose, primitive and reverse flag even
  when the new approach costs more. The patch restores the last accepted
  queue entry for that endpoint before backtracing, including on timeout.
  Otherwise the final arc can belong to a different parent and cause a jump.
  Build and source the patched overlay on each machine that runs this Nav2
  configuration. From the workspace root with ROS 2 Lyrical sourced, prepare
  the overlay once on a workspace without a Smac source checkout:

  ```sh
  nav2_checkout=$(mktemp -d)
  git clone --depth 1 --branch 1.5.3 https://github.com/ros-navigation/navigation2.git "$nav2_checkout"
  git -C "$nav2_checkout" archive HEAD nav2_smac_planner | tar -x -C src
  git -C "$nav2_checkout" show HEAD:LICENSE > src/nav2_smac_planner/LICENSE
  patch -d src -p1 < src/arips_ros2/patches/nav2-1.5.3-lattice-extra-cost.patch
  colcon build --packages-select nav2_smac_planner arips_launch
  source install/setup.bash
  ```

  To update the weights from the workspace root:

  ```sh
  lattice_dir=src/arips_ros2/arips_launch/config/smac_lattice
  python3 src/arips_ros2/arips_launch/scripts/weight_lattice_primitives.py \
    "$lattice_dir/primitives.json" "$lattice_dir/weighted_primitives.json"
  ```

  After building and sourcing the overlay, run the
  [planning regression](../../arips_launch/test/check_lattice_turns.py) with
  `ROS_DOMAIN_ID=42 python3 src/arips_ros2/arips_launch/test/check_lattice_turns.py`.
  It starts a temporary planner server on a synthetic map, checks the curvature
  of an open U-turn and verifies the final pose in a narrow aisle at two grid
  alignments. An oblique goal exercises the tolerance fallback. Consecutive
  poses must stay within one grid diagonal, the largest sample spacing in
  the installed lattice. The test does not send velocity commands.

  [The build](../../arips_launch/CMakeLists.txt) sets the planner selector in
  Nav2's multi-goal tree. When changing planner IDs, check that selector and
  the Stage and route graph trees as well as `planner_plugins`.
- [Plan preview](../../arips_launch/scripts/plan_preview) starts with
  [Nav2](../../arips_launch/launch/nav2.launch.py). Send a
  `geometry_msgs/msg/PoseStamped` to `/plan_goal` in the `map` frame.
  It calls `ComputePathToPose` with `use_start=false` for the current TF pose
  and never requests path execution. Use it while navigation is idle because
  it shares the planner action with navigation. When renaming the planner,
  update the preview's planner ID too.
  In RViz, use a Path display on `/planned_path` with Transient Local durability.
  The node retains the latest successful path until replaced or shut down.
  Failed requests log a warning and leave that path unchanged.
- [Nav2's local costmap](../../arips_launch/params/nav2.yaml) keeps `/dscan`
  on a 2D obstacle layer for ray-traced clearing. Denoising runs after lidar
  marking and before the Spatio-Temporal Voxel Layer (STVL) so it does not
  remove already-filtered Kinect returns that project to non-adjacent cells.
  Inflation runs after both sensors contribute.
- STVL uses `depth_camera_link_corrected` as the sensor origin even though
  the points are expressed in `base_link`. Kinect obstacles expire by time
  decay; the latest cloud is consumed once so a stopped publisher cannot
  keep refreshing old marks. Keep the voxel size aligned with the costmap
  resolution: STVL projects each occupied voxel column into a single cell.
- STVL publishes occupied voxels as `sensor_msgs/msg/PointCloud2` on
  `/local_costmap/local_costmap/stvl_layer/voxel_grid`. The `Local voxels` RViz display subscribes
  directly; the legacy voxel marker converter expects a different type.
  The stock Lyrical STVL 2.7.0 build does not activate this publisher.
  The checkout below includes both the publisher fix and the
  [layer-scoped voxel topic](https://github.com/SteveMacenski/spatio_temporal_voxel_layer/commit/279f067988e803eb0eb4d8668d01ca284c6b60e0).
  To reproduce it from the workspace root with Lyrical sourced:

  ```sh
  git clone --branch ros2 https://github.com/SteveMacenski/spatio_temporal_voxel_layer.git src/spatio_temporal_voxel_layer
  git -C src/spatio_temporal_voxel_layer switch --detach 279f067988e803eb0eb4d8668d01ca284c6b60e0
  colcon build --packages-select openvdb_vendor spatio_temporal_voxel_layer
  source install/setup.bash
  ```

  Building `openvdb_vendor` from source requires
  `ros-lyrical-ament-cmake-vendor-package` even when
  `ros-lyrical-openvdb-vendor` and `libopenvdb-dev` are already installed.
  If CMake cannot find `ament_cmake_vendor_package`, refresh the APT indexes
  with `sudo apt-get update` and install the helper package before rebuilding.

  [Deployment](../../deploy.sh) syncs the upstream source into the robot
  workspace. Build `spatio_temporal_voxel_layer` there and source that
  overlay before restarting Nav2; syncing alone does not update the plugin.

## Diagnosing GeoSegment convergence

For the [segment launch](../../arips_controller/launch/stage_segments.launch.py),
record `/follow_path/_action/feedback` with hidden topics enabled. During
planning, [Server::plan](../../arips_controller/src/segment_controller.cpp)
reports the pose actually used in `feedback.tracking_feedback.robot_pose`.
The stamp comes from the synchronized progress sample. On hardware,
`currentPose()` combines fused odom-to-base at that stamp with the latest
map-to-odom transform. Looking up the entire chain at the feedback stamp
offline can therefore give a different pose. Feedback can also be absent
on early returns, so record `/arips_controller/segment_diagnostics` too.

Compare relative wheel and fused motion over matching progress intervals,
then check map-frame corrections. For final turns, compare wrapped heading
error to `FollowPath.segment_yaw_tolerance`. The [queue](../../arips_controller/src/segment_queue.hpp)
uses that same limit for both retaining a shifted final approach and
accepting arrival. Check drive idle and wheel twist in `retire()` separately.

To distinguish driving through the goal from a rejected stop, align the
pose samples inside both tolerances with the nearest diagnostics by receipt
time. Inspect `queue_remaining`, `executing_id` and wheel twist there.
A nonempty queue prevents arrival even when both errors are small.
Count actual brakes from the controller's command logs separately from
cycles reporting `Stale costmap`. In [Server::blocked](../../arips_controller/src/segment_controller.cpp)
a stale costmap with queued arcs triggers a brake, clears the queue and
invalidates the fit. Multiple stale cycles can describe a single brake.
When the map becomes current, check whether the next fit tries to recover
the exact endpoint while already inside the final XY tolerance.
