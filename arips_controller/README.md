# arips_controller

## GeoSegment navigation on the robot

With the robot's map, localization, odometry fusion, lidar and GeoSegment
serial bridge already running, use the robot's ROS environment and domain.
Build and source the updated `arips_controller` first. Stop any other Nav2
navigation stack and competing velocity publishers.

```bash
ros2 launch arips_controller stage_segments.launch.py use_sim_time:=false
```

This starts only the segment controller, planner, BT navigator and navigation
lifecycle manager. It uses system time for both costmaps and all four nodes.
Stage, RViz, localization and plan preview stay off. The Stage package still
supplies the behavior tree XML. To add plan preview, pass
`enable_plan_preview:=true`.

The robot must supply `/map`, `/dscan`, `/odom` and the TF chain from
`map` through `odom` to `arips_wheel_center`. The segment controller pairs
`/wheel_odom` and `/gseg_progress` by exact stamp and uses the fused
odom-to-base TF at that stamp for position. The EKF and wheel encoders can
have different origins. The BT navigator keeps using `/odom`.

This pipeline sends `/gseg` directly and omits the velocity gate and
collision monitor. Base power management remains external. Hardware motion
has not been verified.

## GeoSegment navigation in Stage

Build from the workspace root with the [local Stage and stage_ros2
changes](../arips_stage/README.md#geosegment-motion) and the workspace's
weighted Smac lattice planner. Use the same ROS environment in each terminal.

```bash
source /opt/ros/lyrical/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=42 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
colcon build --symlink-install --packages-select arips_base_msgs arips_stage arips_controller_msgs arips_controller
source install/setup.bash
ros2 launch arips_controller stage_segments.launch.py gui:=false rviz:=true
```

This starts Stage, its map and localization, the planner, the segment
controller and the BT navigator. Use **Nav2 Goal** in RViz or send a
`NavigateToPose` action. For a separately running Stage, set
`start_stage:=false` and start RViz with the Stage configuration separately.
Run only one navigation launch at a time. For external Stage, leave `use_sim_time` at its default of true.

To preview a route without driving, use **2D Goal Pose** in Stage RViz or
publish a `geometry_msgs/msg/PoseStamped` in the `map` frame to `/plan_goal`.
The launch starts `plan_preview` by default. Display `/planned_path` as a
Path with Transient Local durability. Set `enable_plan_preview:=false` if
you already run the preview node separately.

### Preview the next arcs

The Stage RViz configuration enables **GeoSegment arcs**. In an existing
RViz session, add a MarkerArray display on `/arips_controller/arc_preview`
with Reliable, Volatile QoS. Zoom in on the wheel center.

- **Pink** (`reference`) follows the adjusted path supplied to the controller.
- **Cyan** (`fitted`) shows the full current fit sampled at command boundaries.
  Distant parts are provisional until checked against the rolling costmap.
- **Green** shows the remaining part of the executing arc.
- **Blue** shows arcs already sent and waiting to execute.
- **Orange** shows up to 1.5 seconds of the local planner's prediction
  beyond the queue. A `~` before an ID means it is provisional.

Each dot marks an arc endpoint. In-place turns trace a point 18 cm ahead
of the wheel center. To hide labels and connecting lines, disable the
`segment_ids` and `leaders` marker namespaces.

With no active goal, send `/plan_goal` to see the first predicted arcs.
For interactive stepping, pause and send a **Nav2 Goal**. While paused,
the display recomputes from the current pose without issuing commands.
Step runs the selected count and refreshes the prediction. Replanning,
new obstacles and changed progress can alter the predicted sequence.

### View GeoSegment diagnostics

The Stage RViz configuration opens **Arips Controller Debugging** with
`rviz:=true`. The panel switches to GeoSegment diagnostics when it discovers
the segment server's publisher. It updates while the controller is active,
including while idle or paused. During a **Nav2 Goal**, the panel shows the
acknowledged arc ID, its progress and its nominal linear and angular commands.
**Queue remaining** is nominal time at the latest acknowledged progress.
**Controller** and **Preview** measure separate parts of the timer callback
in steady-clock milliseconds. The panel retains its last values and shows
**Stale** after one second without an update.

The launch enables `FollowPath.enable_diagnostics` by default. Change it live
or inspect the messages directly with

```bash
ros2 param set /segment_controller FollowPath.enable_diagnostics true
ros2 topic echo /arips_controller/segment_diagnostics
```

### Controller behavior

[Stage parameters](config/stage_segments.yaml) select a dedicated
[planner](src/precise_lattice.cpp) that distributes the lattice's grid
rounding offsets over path length, preserves pivot locations and rechecks
the padded footprint. It passes exact endpoints to the existing Stage
behavior tree. The [server](src/segment_controller.cpp) implements the
standard `FollowPath` action. The segment launch omits the velocity gate,
docking, smoother and collision monitor.

The [fitter](src/biarc.hpp) splits at direction changes, tries straight
lines and circles, then searches asymmetric tangent-connected biarcs
and short Dubins circle-line-circle alternatives. It scores wheel reversals,
changes in normalized wheel rates, curvature and deviation. Each candidate
is checked against the ordered polyline at equal fractions of travel.
An interpolation error bound covers the intervals between samples. If a
span cannot fit within 10 mm, the fitter subdivides. A checked turn in
place remains available when a moving approach fails. A continuous path
can still require a stop for an inner wheel to change direction.

The tight fit is also the fallback. For moving legs with multiple arcs and
no requested pivot, the [smoothing pass](src/smooth_curve.hpp) averages
curvature over distance. It preserves the total turn and corrects the
endpoint by adjusting travel and the intermediate headings. This spreads
steering over the approach, including a final curve. The controller tries
progressively shorter smoothing windows if the wider turn does not fit.
It checks the serialized arcs against the original ordered path (up to
100 mm, capped by `max_deviation`) and the local footprint check. A candidate
must use fewer commands than the tight fit. The 10 mm recovery trigger still
measures the difference from the expected queue endpoint, so deliberate
rounding does not itself trigger a refit.

The [timing pass](src/fitted_tracker.hpp) limits linear, angular, centrifugal
and wheel speeds, then propagates acceleration and braking limits in both
directions. The ramp uses the smaller of `lin_decelleration` and 2 m/s².
Each 100 ms command carries its share of signed distance and yaw. The
drive enforces actual wheel ramps. A change in curvature can
limit speed even on a clear path because the drive bounds changes in
normalized wheel rates. Smoothed curves account for curvature change per
metre and sample one continuous speed profile at 100 ms intervals. A moving
refit takes its entry speed from the last retained command, limited by
the wheel junction and available braking distance. The velocity plugin
retains pure pursuit.

Preview and execution use independent cursors over the same fitted commands.
A partial pause, braking or a pose discrepancy triggers a new fit from the
projected queue endpoint. The 10 mm tight fitting corridor applies to the local reference.
When localization shifts by more than this, the controller projects the
corrected pose through committed motion to a feasible queue boundary.
It blends the XY offset back to zero with a cubic fade over up to 45 cm
for a 5 cm jump, shortening the blend at a leg boundary. Each correction
uses the original active leg, so offsets cannot move the deviation limit.

The segment server accepts up to `FollowPath.max_deviation` (0.15 m)
from the active path. Larger deviations cause a brake and action failure.
`FollowPath.goal_xy_tolerance` (0.065 m) applies only after the final
command retires and the robot stops with the required heading. If a shift
during the last 6.5 cm still projects inside tolerance, the controller
keeps the queued approach. The tighter segment tolerance still guides
fitting. Both new parameters are set at startup.

Candidate footprint checks cover the first metre around the predicted
start. The controller checks the upcoming collision horizon on refill.

The controller pairs odometry and progress with identical timestamps.
It checks the remaining queued footprint every 40 ms with the latest local
costmap. Set the **scan source's** max_obstacle_height as well as the layer's.
The source defaults to zero on Lyrical, below Stage's 1 mm laser height.
A predicted collision sends an immediate brake request and planning resumes
from rest when clear. Persistent blockage fails the action after 3 seconds.
The scan, costmap and communication delays still limit stopping distance.

- On `/segment_controller`, `FollowPath.queue_time` sets the nominal refill
  target in seconds (default 1.0, greater than zero and at most 5.0). The
  controller refills in 100 ms arcs and queues at most 50, including the
  executing arc. Speed ramps can extend execution.
- `FollowPath.lead_time` sets the minimum time ahead for a replan cut and
  the predicted lookahead for a pause cut (default 0.1 s, finite and
  nonnegative). If no replan cut is available, finish safe queued motion
  before restarting. Both settings support live `ros2 param set` and can be
  set at startup under `FollowPath` in [stage_segments.yaml](config/stage_segments.yaml).
- The **Arips Controller Debugging** panel switches to **Pause**, **Resume**
  and **Step** when the segment server is present. Pause brakes immediately
  for infeasible cuts.
  From pause, set a count and press Step for that many arcs of the active goal.
  Reaching the goal or an obstacle can end motion earlier.
- The pause service is `/arips_controller/set_paused` (SetBool). The server
  reports `/arips_controller/paused` (Bool, transient local) and consumes
  `/arips_controller/step` (UInt32). Any `/cmd_vel`, including zero, aborts
  an active unpaused goal. Pause before teleoperating.

### Navigation regression

Launch a fresh isolated world with `gui:=false rviz:=false odom_drift:=false`.
In the second terminal, run the following command from the workspace root.
It moves Stage, injects a temporary laser obstacle and shuts down the Nav2
lifecycle nodes. Repeat with a fresh launch and `odom_drift:=true`.

```bash
python3 src/arips_ros2/arips_controller/scripts/check_navigation.py
```

Compare integrated arcs against wheel-center ground truth at reported
progress fractions (1 mm, 0.1° maximum). Measure lateral distance to the
ordered path every centimetre (10 mm at the 95th percentile, 25 mm maximum)
and final pose after settling (5 mm, 0.5°). Report aligned odometry drift
separately. The Stage localizer pairs truth and odometry at the same
simulation stamp before correcting map to odom. Mixing ticks during a
tight turn can trigger unnecessary replans. The regression integrates the
sent commands separately, checks a 90° arrival and drives 100 mm radius
S-bends forward and backward without pivot commands.
The server itself uses TF, odometry and progress.

#### Required tuning-map routes

After every controller code change, run all five routes in the `map_tuning`
Stage simulation. Use the GeoSegment Stage launch above on `ROS_DOMAIN_ID=42`.
Run each route independently. With navigation idle, publish its **From** pose
as a `geometry_msgs/msg/PoseStamped` on `/teleport` with `header.frame_id` set
to `map`. Confirm the start pose on `/ground_truth` before sending its **To**
pose to `/navigate_to_pose` as a `nav2_msgs/action/NavigateToPose` goal in the
same frame.

A route passes when the action returns `SUCCEEDED` and the stopped robot is
within the configured position and heading tolerances of the **To** pose.
All five routes must pass. Record the action result and final pose for each.

Translations are `(x, y, z)` in metres. Quaternions are `(x, y, z, w)`.
The recorded values are rounded. Normalize each quaternion before publishing.

| Scenario | From translation | From quaternion | To translation | To quaternion |
| --- | --- | --- | --- | --- |
| Basic straight | `[-2.100, 3.400, 0.000]` | `[0.000, 0.000, 0.000, 1.000]` | `[0.500, 3.400, 0.000]` | `[0.000, 0.000, 0.000, 1.000]` |
| Medium 180° turn | `[-1.175, 3.441, 0.000]` | `[0.000, 0.000, 0.0, 1.000]` | `[-1.108, 2.364, 0.000]` | `[0.000, 0.000, 1.000, -0.026]` |
| Bigger 90° turn | `[-1.354, 3.330, 0.000]` | `[0.000, 0.000, 0.024, 1.000]` | `[0.122, 2.124, 0.000]` | `[0.000, 0.000, 0.696, -0.718]` |
| Some way | `[0.122, 2.124, 0.000]` | `[0.000, 0.000, 0.696, -0.718]` | `[2.491, 4.389, 0.000]` | `[0.000, 0.000, 0.006, 1.000]` |
| Turnaround | `[2.491, 4.389, 0.000]` | `[0.000, 0.000, 0.006, 1.000]` | `[-0.484, 4.272, 0.000]` | `[0.000, 0.000, 0.999, 0.036]` |

#### Speed and arrival regression

Run each command with a fresh headless Stage launch, diagnostics enabled,
`odom_drift:=false` and `ROS_DOMAIN_ID=42`. Both tests shut down navigation.

```bash
python3 src/arips_ros2/arips_controller/scripts/check_tuning_routes.py --csv /tmp/routes.csv
python3 src/arips_ros2/arips_controller/scripts/check_tuning_routes.py --arrival
```

The CSV pairs Stage ground truth with the latest controller diagnostics.
Use the magnitude of the map-frame velocity for speed. The X component
alone goes to zero when driving along Y. Compare speed dips and elapsed
time with the same routes before tuning. Check queue depth at dips to
distinguish commanded braking from running out of commands.

The separate arrival test drives straight into a 0.5 m radius quarter
circle. Check for over 0.20 m/s through the join, less than 5 degrees of
turning below 0.05 m/s and a settled goal within tolerance. The low-speed
measure includes both pivots and turns while crawling. The tighter
precision checks in `check_navigation.py` remain in effect on its routes.

### Localization jump regression

Build `stage_ros2` alongside the packages above. Start a fresh headless
segment launch for each run. Keep both terminals on the same isolated
ROS domain. Run from the workspace root with the sourced overlay.

```bash
python3 src/arips_ros2/arips_controller/scripts/check_jumps.py --seed 42
```

Use `--smoke` for one 5 cm shift on a bend or `--random-only` for
a random out-and-back run. The test publishes relative map translations
on `/localization_jump` and logs the first affected sample from
`/localization_jump_applied`. Random radii range from 0 to 5 cm with
intervals of 0.5 to 3 seconds of simulation time. The seed reproduces
the requested sequence, while actual application times depend on scheduling.
The test removes injected translations when checking physical motion and
keeps them in the map-frame trajectory and endpoint measurements.

For manual runs, shut down Nav2 while Stage still publishes the clock,
then stop the launch. Otherwise costmap deactivation can wait for simulated
time. The controller links the costmap layers library through node destruction
because unloading it earlier caused a Lyrical callback group cleanup crash.

```bash
ros2 service call /lifecycle_manager_navigation/manage_nodes nav2_msgs/srv/ManageLifecycleNodes '{command: 4}'
```

## Velocity controller

ROS 2 Lyrical Stage prototype. The [Stage navigation launch](launch/stage_nav2.launch.py)
overlays the shared Nav2 parameters in a temporary file. It keeps the velocity
smoother and collision monitor. Docking normally also publishes directly to
`/cmd_vel`, so this launch leaves the unused docking server unconfigured.
Use only one navigation launch at a time.

## Clock selection

The launch defaults to simulated time for Stage. For system time, use the
robot's ROS environment with its base, sensors and localization running.

```bash
ros2 launch arips_controller stage_nav2.launch.py use_sim_time:=false
```

This changes the clock for both Nav2 and the velocity gate. The gate
still starts disabled. Run any separate RViz instance on the same clock.
Hardware operation has not been verified.

## Run in Stage

Build from the workspace root with the [Stage prerequisites](../arips_stage/README.md)
already installed.

```bash
colcon build --symlink-install --packages-select arips_controller_msgs arips_controller
ROS_DOMAIN_ID=42 colcon test --packages-select arips_controller_msgs arips_controller
```

In each terminal, from the workspace root, use the same ROS environment.

```bash
source /opt/ros/lyrical/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=42
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
```

Run these commands in separate terminals.

```bash
ros2 launch arips_stage stage.launch.py gui:=false
ros2 launch arips_controller stage_nav2.launch.py
rviz2 -d "$(ros2 pkg prefix --share arips_stage)/config/stage.rviz" --ros-args -p use_sim_time:=true
```

The Stage configuration includes the **Arips Controller Debugging** panel
and a MarkerArray display on `/arips_controller/wheel_markers`. The two red
lines trace the wheels in `arips_wheel_center` for the controller command
before smoothing, collision monitoring and gating. Wheel separation defaults
to 0.40 m and the projection lasts 0.5 s. A stopped wheel has no line.
For commanded turning radii from 0.05 to 5 m inclusive, a thinner red
line traces one metre from the wheel center in the commanded direction.
It uses constant curvature and is independent of the wheel time horizon
and collision simulation. Straight motion and pivots remove this line.

Forwarding starts disabled. The panel has one button that alternates between
**Enable velocity** and **Disable velocity**. The label below it shows the
current state from `/arips_controller/enabled` (transient-local `std_msgs/Bool`),
including changes made by other service clients. Enable forwards only
subsequent commands. Disable sends a single zero and then suppresses commands.
Disabling does not cancel the goal or pause Nav2's
progress timeout. The gate only controls traffic routed through it. Check
`ros2 topic info /cmd_vel --verbose` for unexpected publishers.

```bash
ros2 service call /arips_controller/set_enabled std_srvs/srv/SetBool '{data: true}'
ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
    '{pose: {header: {frame_id: map}, pose: {position: {x: -1.4, y: 3.25}, orientation: {w: 1.0}}}}'
ros2 service call /arips_controller/set_enabled std_srvs/srv/SetBool '{data: false}'
```

To reproduce the segment test from Stage's initial pose, send an oriented
map path to `/follow_path` using `FollowPath` and `general_goal_checker`.
The sequence of (x, y, yaw) in metres and radians is
(-2.10, 3.40, 0), (-1.80, 3.40, 0), (-1.95, 3.40, 0),
(-1.95, 3.40, -π/2), (-1.95, 3.25, -π/2).
Expect forward, reverse, clockwise pivot, then forward. During the pivot
the left trace extends forward and the right trace backward.

## Live tuning

Select `/controller_server` in rqt and edit the `FollowPath.*` tuning
parameters. The controller takes a consistent snapshot at the start of
each cycle, including during an active goal. Changes last until the node
restarts. Edit the [Stage overlay](launch/stage_nav2.launch.py) to change
startup values.

With forwarding disabled and a straight path active in free space, try

```bash
ros2 param set /controller_server FollowPath.lookahead_dist 0.35
ros2 param set /controller_server FollowPath.max_vel 0.06
```

Check **Lookahead**, **Linear** and **Speed limit** in the debugging panel.
Proximity and collision retries can shorten the lookahead. Curvature and
Nav2 speed limits can reduce the commanded speed below the new maximum.
Absolute speed limits remain in effect and percentage limits track the
updated maximum.

## Cycle diagnostics

The [velocity-controller Stage overlay](launch/stage_nav2.launch.py) enables
`FollowPath.enable_diagnostics` by default. The
plugin default is false. Toggle publication while the controller runs with

```bash
ros2 param set /controller_server FollowPath.enable_diagnostics true
ros2 topic echo /arips_controller/diagnostics
```

Each [ControllerDiagnostics](../arips_controller_msgs/msg/ControllerDiagnostics.msg)
uses the same cycle stamp as the two paths. The panel displays the latest
command before smoothing and gating. It keeps the last values and shows
**Stale** after one second without an update. A valid command can be zero
at a segment boundary. A blocked cycle reports zero and the reason.

The six timing fields use steady-clock milliseconds, even under simulated
time. **Cycle interval** measures the gap between plugin entries and is zero
on the first call after reset. **Controller** measures plugin execution
through diagnostics preparation. **TF**, **Costmap wait**, **Simulation**
and **Publishing** cover the two transform lookups, waiting for the local
costmap mutex, all collision trials, and preparing and publishing paths
and markers. Nav2 work outside the plugin is excluded from Controller.

With diagnostics enabled, a `Control timing` warning records a breakdown
when execution exceeds one controller period or the interval exceeds
1.5 periods (40 and 60 ms at 25 Hz). The log includes the diagnostics
send in the plugin total and reports it separately. The message itself
cannot time its own send. For a long interval, check the preceding cycle's
execution time as well as work outside the plugin.

On Nav2 1.5.3, `ControllerServer::transformedPlanAndGoal()` transforms
the path endpoint into the local costmap frame at the robot pose timestamp
before invoking the plugin. On hardware this lookup has taken over 100 ms
while the plugin ran in under 2 ms. To investigate a recurrence, compare
the requested timestamp with the latest available `map` → `odom` stamp
in the controller server's TF buffer immediately before the lookup.
Monitoring only the latest common transform can miss this wait.

In a hardware comparison at 25 Hz, the server missed seven deadlines in
two completed goals. After setting SLAM Toolbox's `restamp_tf` to true
and `transform_publish_period` to 0.015 s with `transform_timeout` at
0.2 s, seven subsequent goals completed without a missed control deadline.
Both settings changed together. Restamping can keep TF current even if
localization corrections stall, so check scan freshness independently.

**Speed limit** identifies the controlling constraint, including
`max_vel`, `nav2_speed_limit`, `max_rot_vel` or `max_centrifugal_accel`.
Centrifugal acceleration is the magnitude of linear speed times yaw rate.
**Near obstacle** records any threshold crossing during this cycle.
**Close lookahead** indicates whether that crossing shortened the pursuit
distance. Proximity affects the target and can indirectly affect speed
through curvature. **Target distance** measures the straight line from
the predicted start to the final target, which can differ from the
lookahead on bends or at segment ends.

## Segment braking

The controller measures the remaining polyline length from the projected
robot pose to the end of the current segment. A final driving segment uses
`goal_crawl_distance` (formerly `goal_crawl`). Every other drive, including
one followed by a pivot, uses `segment_end_crawl_distance`. Both default
to 0.03 m in the plugin and 0.06 m in the Stage overlay. Set either to zero
to remove its crawl region. Both support live tuning.

For each real and simulated tick, let `v_max` be the maximum speed after
any external Nav2 speed limit. The ramp length is
`v_max² / (2 * lin_decelleration)`. Braking begins at that length plus
the applicable crawl distance. The speed cap drops linearly with remaining
distance from `v_max` to `min_vel`, then holds until the endpoint tolerance
is met. The distance profile does not imply constant acceleration in time.
Both velocity components scale together to preserve curvature and direction.
Stricter limits still apply. The limiter reports `segment_braking`,
`segment_end_crawl` or `goal_crawl` when this cap reduces the command.

With the Stage settings of 0.30 m/s, 0.10 m/s² and 0.03 m/s minimum,
braking begins at 0.51 m remaining. The speed cap is 0.165 m/s at 0.285 m
and reaches 0.03 m/s at 0.06 m. The panel's **Stop distance** uses measured
odometry speed and can differ from the ramp length.

## Lookahead and collision checking

Add an RViz Path display on `/arips_controller/lookahead_points` (nav_msgs/Path).
Set **Pose Style** to **Arrows** or **Axes** so that a single point is visible.
Each message contains the current cycle's targets in trial order, starting at
the selected distance and including every collision retry. Each target has the plan frame
and interpolated path heading or pivot yaw. A clear first trial produces one
pose. The last pose is the selected target on success. If all trials fail,
the path still shows the rejected targets. A collision at the starting pose
prevents any trial and produces an empty path. Targets clamped to a segment
endpoint can overlap.

Add a second Path display on `/arips_controller/foward_sim_path` for the
actual poses sampled during collision checking. It shows the selected
trial, or the last failed trial through its first collision. A collision
at the starting pose produces a single pose. Both paths use the plan
frame and the same cycle timestamp.

Each cycle starts at the latency-compensated pose. The [rollout](src/motion.hpp)
recomputes velocity at `controller_frequency` over `collision_lookahead_time`
(default 1.5 s). At 25 Hz this checks the initial pose and 38 predicted poses,
including the final partial time step.
It assumes immediate execution of each simulated command from the predicted
start and a static snapshot of the local costmap. It does not model downstream
smoothing, moving obstacles or continuous motion between samples.

At the start and each predicted pose, the controller samples the local
costmap at `arips_wheel_center`. If a cost exceeds `close_obstacle_cost_threshold`
(integer 0–255, default 0), it restarts prediction from the same pose with
`lookahead_dist_close_obstacle` (default 0.10 m) whenever that shortens the
lookahead. This switch consumes no collision retry and adds no extra target
to the displayed path. Each new cycle starts with the nominal distance.

The [footprint check](src/collision.hpp) uses Nav2's filled padded polygon,
including the offset from the wheel center. Lethal, unknown and out-of-map
cells block the trial. Inflation alone does not. On collision the controller
halves the pursuit distance up to `lookahead_collision_halfing` times
(default 2). The default candidates are 30, 15 and 7.5 cm in free space
or 10, 5 and 2.5 cm near obstacles. The Stage overlay uses 20, 10 and 5 cm
or 12, 6 and 3 cm respectively. Each trial starts
from the same segment progress. Only the first step of a successful trial
is committed. If all fail, the plugin raises `NoValidControl`. The Stage
controller server sends zero while retrying, then aborts with error 104
if the obstruction persists through its configured patience interval.

Add a MarkerArray display on `/arips_controller/collision_markers`.
Each rejected trial shows its first colliding padded footprint in orange,
with red squares for lethal cells and yellow squares for unknown cells.
The squares match the local costmap resolution. An out-of-map footprint
shows only its outline. Marker IDs follow the zero-based trial order.
A collision at the starting pose produces one set of markers before any
lookahead is tried. Collision markers have no timeout. Each hit updates
the corresponding trial ID in place. Earlier hits remain visible through
failures, idle periods and successful retries with a shorter lookahead.
Only a successful command with no rejected trials clears all markers.

## Implementation and limits

[Controller](src/controller.cpp) segments the raw plan received through
`newPathReceived`. The path handler's inversion and rotation enforcement are
disabled in the overlay. [Tracking](src/motion.hpp) uses a fixed lookahead
and limits speed with both angular speed and centrifugal acceleration while
preserving curvature. The Stage yaw tolerance is 0.025 rad to finish inside
the goal checker's 0.035 rad. The pose is predicted from the latest stamped
TF and measured odometry twist to ROS time plus 50 ms.

This prototype uses endpoint yaw correction and a zero command at transitions.
The Dubins approach is still pending. The downstream smoother can
continue moving after a raw stop. Short or overshot segments can fail to
converge. Use in simulation.

For a reverse crawl test, start at (-1.75, 3.40, 0) in Stage and send a
straight path to (-2.10, 3.40, 0). With the Stage overlay expect
negative linear velocity during braking and a -0.03 m/s crawl. Avoid an
out-and-back test that crosses the final pose with matching yaw on the
outbound leg. Stage's general goal checker can complete the action on
that first crossing before the controller reaches the reversal.
