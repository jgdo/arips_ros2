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
  The [collision patch](../../patches/nav2-1.5.3-lattice-exact-collision.patch)
  makes the lattice search check the exact footprint. Stock Smac moves the
  footprint to a cell center, rounds the heading to 5 degrees and skips poses
  within one cell diagonal, although a primitive can turn by 30 degrees
  between two poses. `PreciseLattice` checks its result exactly, so in narrow
  passages it rejected paths that the search considered free, with "Adjusted
  lattice path intersects obstacle" and no second attempt. The patched search
  interpolates every primitive to half a cell of footprint motion. It draws
  the swept cells of each primitive only once per plan, which works because
  all poses of a search share one offset within their cells. On a recorded
  costmap with 400 requests, these rejections fell from 90 to 7 and mean
  planning time rose from 0.12 to 0.24 s. The unit tests of the patched
  package cover both checks. `test_smac_2d`, `test_smac_hybrid` and
  `test_smac_lattice` crash with and without this patch.

  Packages that derive from the planner, such as `arips_controller`, compile
  its header templates. Rebuild them after changing Smac.

  Build and source the patched overlay on each machine that runs this Nav2
  configuration. From the workspace root with ROS 2 Lyrical sourced, prepare
  the overlay once on a workspace without a Smac source checkout:

  ```sh
  nav2_checkout=$(mktemp -d)
  git clone --depth 1 --branch 1.5.3 https://github.com/ros-navigation/navigation2.git "$nav2_checkout"
  git -C "$nav2_checkout" archive HEAD nav2_smac_planner | tar -x -C src
  git -C "$nav2_checkout" show HEAD:LICENSE > src/nav2_smac_planner/LICENSE
  patch -d src -p1 < src/arips_ros2/patches/nav2-1.5.3-lattice-extra-cost.patch
  patch -d src -p1 < src/arips_ros2/patches/nav2-1.5.3-lattice-exact-collision.patch
  colcon build --packages-select nav2_smac_planner arips_launch arips_controller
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

### Kinect obstacles with the tracking controller

[tracking.yaml](../../arips_controller/config/tracking.yaml) is separate from
`nav2.yaml` and has its own STVL layers. STVL has no rate limit of its own. It
keeps the newest cloud and marks it at the costmap update, so
`update_frequency: 3.0` limits the global costmap to 3 clouds per second (and
its lidar updates too). Do not set `expected_update_rate` on the cloud:
the robot would stop whenever the Kinect is off.

Keep `voxel_decay` of the local costmap well above `blocked_timeout` and
`route_blocked_timeout` plus the planning retries of the behavior tree. The
Kinect cannot see an obstacle directly in front of the stopped robot, so its
marks are not refreshed. If they expire, the robot drives on into it.

The `kinect`, `decay` and `load` parts of
[check_tracking.py](../../arips_controller/scripts/check_tracking.py) cover
this with a synthetic cloud. On a desktop, a cloud at 15 Hz raised the CPU
load of the controller from 6 to 8 % of one core and of the planner from 3.3
to 3.7 %. The load on the robot has not been measured.

### Clearing outdated map obstacles

[MapClearingObstacleLayer](../../arips_nav2_costmap_plugins/src/map_clearing_obstacle_layer.cpp)
is Nav2's obstacle layer plus removal of static map obstacles the lidar sees
through. It must follow the static layer directly. Layers after it, such as
STVL and the semantic doors, cannot be cleared by it.

Do not use the stock `combination_method: 0` instead. Without
`track_unknown_space` it replaces the whole map with free space. With it, the
[footprint check](../../arips_controller/src/collision.hpp) treats unknown map
cells as obstacles. It also erases wall cells: in three robot recordings, 60
to 65 % of the map obstacle cells in lidar reach, mostly wall edges shifted by
one or two cells. With `keep_distance: 0.10`, 12 to 17 % were cleared at the
end of these recordings. `keep_distance` should stay above the usual
localization error, or walls get gaps.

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

Compare relative wheel and fused motion over matching header-stamp
intervals, then check map-frame corrections. In one hardware recording,
a straight stretch measured 0.500 m in wheel odometry, 0.543 m in fused
odometry and 0.555 m in scan matching. This difference alone can cross
a centimetre-scale refit threshold several times during a long cruise.
Independent distance measurements are needed to identify calibration
error. The [bias regression](../../arips_controller/README.md#localization-jump-regression)
exercises sustained disagreement without changing wheel calibration.

To identify a commanded speed dip, compare successive linked `/gseg`
commands with the queue time and `refit_reason` at publication. The dip
can occur a full queue later at the wheels. An idle progress sample with
multiple queued successors does not prove they ran. The server discards
the outstanding fit and replans from measured pose and the last acknowledged
cursor. For final turns, compare wrapped heading error at rest to
`FollowPath.goal_yaw_tolerance`. The [tracker](../../arips_controller/src/fitted_tracker.hpp)
can retain a shifted finish based on its predicted XY error and settle
the heading afterwards.

To distinguish driving through the goal from a rejected stop, align the
pose samples inside both tolerances with the nearest diagnostics by receipt
time. Inspect `queue_remaining`, `executing_id` and wheel twist there.
A nonempty queue prevents arrival even when both errors are small.
Count actual brakes from the controller's command logs separately from
cycles reporting `Stale costmap`. In [Server::blocked](../../arips_controller/src/segment_controller.cpp)
a costmap still stale after the static-layer refresh triggers a brake for
queued arcs, clears the queue and invalidates the fit.
Multiple stale cycles can describe a single brake.
After a brake near the goal, check for the `Final orientation` state and
zero linear commands. See the [terminal regression](../../arips_controller/README.md#localization-jump-regression)
for a rotating position offset that exercises this behavior.


On Nav2 Lyrical, `StaticLayer::incomingMap` buffers each replacement full
grid and sets the layer non-current until a costmap update consumes it.
Periodic map publication can therefore trigger periodic stops even with
healthy scan and TF streams. Include `/map` in the bag to check the timing.
[SegmentCostmap](../../arips_controller/src/segment_controller.cpp) processes
pending static maps under the costmap update loop mutex and rechecks
freshness before motion. Use the [map refresh regression](../../arips_controller/README.md#map-refresh-regression)
to check unchanged and obstructed grids.

## Why navigation uses /cmd_vel instead of queued arcs

The drive limits the speed at a join between two GeoSegments to about
`0.008 / d` m/s, where `d` is the largest change in wheel speed relative to
the faster wheel ([junction](../../../stage_ros2/src/arips_drive/geo_segment.h)).
A small curvature step at cruise speed therefore causes a hard dip. In two
hardware recordings this explained 49 of 66 dips, both inside a plan and at refits.
Frequent steering corrections are incompatible with that limit. `/cmd_vel`
only has the wheel acceleration ramp. An earlier recording showed about
40 ms delay and 0.005 m/s RMS linear error.

In four recordings, fused odometry measured 6 to 12% more distance than the
encoders on straights, while rotation mostly agreed. Localization shifted the
pose by 1 to 4 cm about once per second. The
[tracking controller](../../arips_controller/README.md#path-tracking-on-cmd_vel)
compensates for both. The distance ratio relies on the lidar scale and has
not been confirmed with a tape measure.

### Residual lateral error on the robot

The [tracker](../../arips_controller/src/path_tracker.hpp) has no integral
term, so a constant error in the measured direction of travel makes it settle
beside the path. Stage shows almost no such error.

With the static laser yaw at 3.14159, scan matching saw the robot move 1.0 to
2.4 degrees to the left of its reported heading in six recordings, while the
encoders reported none. The
[laser transform](../../arips_launch/launch/lidar.launch.py) now uses 3.118.
One recording was compared before (4 goals) and after (6 goals):

| | 3.14159 | 3.118 |
| --- | --- | --- |
| Heading offset fitted to `/csm_odom` | +1.4 deg | +0.4 deg |
| Typical lateral error per goal | 14 to 28 mm | 3 to 26 mm |
| Mean error on planned straights | 17 mm left | 3 mm left |
| Mean error on planned right / left curves | 22 mm left / 1 mm right | 10 mm left / 13 mm right |

The constant offset is gone. What remains points to the outside of curves in
both directions and is largest on tight ones (up to 47 mm).

Part of it may come from the modelled distance between wheel axis and lidar.
In these recordings the lidar was modelled directly above `base_link`, 116 mm
behind `arips_wheel_center`. Turns on the spot in six recordings, to the left
and to the right, put it 8 to 14 mm (mostly about 10 mm) farther back. The
laser transform now places the lidar 10 mm behind `base_link`. The next
recording confirmed this: the fitted forward offset went from -11 mm to
0 +- 1 mm, and planned curves no longer showed an error to the outside.

That recording replanned every second, which the behavior tree no longer does. Each plan starts at the robot and
resets the lateral error, so its lateral errors are not comparable with
recordings that plan once per goal. More than 2 s after a plan the median was
10 mm (12 mm before), the 90th percentile 17 mm (28 mm before). Its fitted
heading offset was +0.9 degrees at an unchanged yaw of 3.118, against +0.4
before, so the fit varies by about half a degree between recordings.

With periodic replanning, a localization shift shortly before the goal can produce a
short plan with several pivots. One goal with 0.5 m left got 7 legs after
`map` to `odom` had turned by 3 degrees in 2 s, and ended 27 mm off.

To repeat the measurement, fit `lateral = a * forward + d * turn` over 0.4 s
intervals of `/csm_odom`. `a` is the heading offset in radians and `d` the
forward position of the tracked point relative to the turning point. Compare
lateral error with the planned curvature, not the commanded one, because the
feedback itself steers against the error.
