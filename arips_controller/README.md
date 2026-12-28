# arips_controller

## Path tracking on /cmd_vel

The [tracking controller](src/tracking_controller.cpp) plans smooth geometry
once per goal and steers along it with feedback at 25 Hz. It replaces the
GeoSegment queue below for normal navigation. The queue remains available
as a fallback. Run only one of the two launches at a time.

On the robot, with map, localization, odometry fusion, lidar and the serial
bridge running, and no other navigation stack or velocity publisher:

```bash
ros2 launch arips_controller tracking.launch.py use_sim_time:=false
```

In Stage, omit the argument and use `gui:=false rviz:=true` as needed.

`behavior` selects the [behavior tree](../arips_stage/config). The default
`navigate_to_pose_replanning` plans once per goal, and again only when an
obstacle blocks the route, at most five times. If there is no way around, it
tries for two more seconds, then the goal fails. `behavior:=navigate_to_pose` never
plans again.

### How it works

- The [reference path](src/reference_path.hpp) ends at the requested pose.
  Turns in place split it into legs. Speed is a function of position, so an
  error in progress never moves the stopping point.
- The [tracker](src/path_tracker.hpp) predicts the pose over the command
  delay and corrects lateral and heading errors through the curvature.
- A localization shift is hidden from the steering at first and fades in
  with `correction_time`. It never triggers a new plan. Collision checks and
  the arrival check use the measured pose.
- At the goal the robot stops, then turns to the final heading. It does not
  drive again to remove a position error. Beyond `goal_xy_tolerance` the
  action fails and reports the distance. Goals closer than `min_travel` only
  change the heading.
- Linear commands are divided by `wheel_scale`, the ratio of fused to encoder
  distance. The estimate uses straight stretches without slip. It starts at
  the launch argument `initial_wheel_scale` (1.09 on the robot, 1.0 in Stage).
- An obstacle on the predicted path lowers the speed so that the robot can
  stop before it. A costmap that stays stale beyond `stale_grace_time`, or
  missing odometry, ramps the robot down. Motion resumes by itself within
  `blocked_timeout`, otherwise the action fails. An obstacle gives the error
  `NO_VALID_CONTROL`, every other cause `PATIENCE_EXCEEDED`.
- Five times per second the controller also checks the rest of the route, as
  far as the local costmap reaches (about 1.2 m ahead). An obstacle that stays
  on it for `route_blocked_timeout` (1 s) stops the robot and ends the action
  with `NO_VALID_CONTROL`, so the new plan starts with room to go around.
  `route_contact_distance` in the diagnostics shows the travel to it.
- The robot stops `obstacle_margin` (10 cm) before contact. The planner
  rejects an occupied start, and the global costmap is coarser and has more
  padding than the local one.
- Both costmaps also take obstacles from the
  [Kinect filter](../arips_launch/launch/pcl_filter.launch.py), between 0.25
  and 1.5 m high and up to 3 m away. They are forgotten 8 s after they were
  last seen. Without the Kinect, navigation uses the lidar alone.
- The lidar removes map obstacles it sees through, for example furniture that
  has moved, unless it sees an obstacle within 10 cm. They return after 60 s
  out of view. The Kinect never removes map obstacles.
- Door edges from `/semantic_map` always stay obstacles, so this launch does
  not drive through doorways, even with the door open. Without that topic
  there are no door edges, and nothing warns about it.
- Another publisher on `/cmd_vel` aborts the goal unless it is paused with
  `/arips_controller/set_paused`. Single-arc stepping is not available.

### Tuning

Parameters are in [tracking.yaml](config/tracking.yaml) and are read again
for every goal. `controller_frequency` and `initial_wheel_scale` need a restart.

| `FollowPath.` parameter | Effect |
| --- | --- |
| `max_vel` | Cruise speed. Use 0.1 for a first run. |
| `convergence_distance` | Travel over which an error decays. Increase it if the steering is nervous. |
| `correction_time` | Increase it if localization shifts are visible in the motion. |
| `smoothing_tolerance` | Largest distance between the smoothed and planned path. |
| `control_latency` | Delay from command to wheel motion. Increase it if the robot weaves. |

In RViz, compare `/arips_controller/reference_path` (Transient Local) with
`/arips_controller/predicted_path`. For a dip, look at `limiter`,
`planned_speed` and `obstacle_speed_cap` in
`/arips_controller/tracking_diagnostics`
([fields](../arips_controller_msgs/msg/TrackingDiagnostics.msg)).

### Regression

Start `tracking.launch.py gui:=false rviz:=false odom_drift:=false` on
`ROS_DOMAIN_ID=42` afresh for each part, then run

```bash
python3 src/arips_ros2/arips_controller/scripts/check_tracking.py routes1
```

The parts are `routes1`, `routes2` (the five tuning routes), `shapes`,
`jumps`, `controls`, `obstacle`, `map_clearing`, `early`, `kinect` and `decay` (a
synthetic Kinect cloud) and `load` (CPU time with and without that cloud). To run several at once on the same
domain, start each launch and check pair in its own network namespace
(`unshare -rn`, bring up `lo`) with `FASTDDS_BUILTIN_TRANSPORTS=UDPv4`.
The [unit tests](test/test_path_tracker.cpp) add a base with a 10% wheel
scale error, which Stage does not simulate.

## GeoSegment navigation on the robot (fallback)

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

The [SegmentDiagnostics](../arips_controller_msgs/msg/SegmentDiagnostics.msg)
fields below help distinguish a map refresh from a stop.

| Panel | Topic fields | Interpretation |
| --- | --- | --- |
| Static, obstacle and inflation layers | `static_layer_current`, `obstacle_layer_current`, `inflation_layer_current` | Each named plugin's current flag at tick start, before a possible refresh. An absent plugin also reads false. |
| Forced refreshes | `costmap_refresh_count` | Cumulative controller calls to `updateMap()` since configuration. Regular costmap updates are excluded. |
| Last refresh | `costmap_update_duration_ms` | Most recent forced call duration in steady-clock milliseconds, excluding the lock wait. Zero before the first call. |
| Scan age | `last_scan_age` | Timer stamp minus latest received `/dscan` header stamp, in seconds. The panel shows a dash for the initial value of -1. |
| Last brake | `brake_reason` | Reason for the most recent immediate brake, retained through recovery and idle until the next accepted goal. Empty before a brake. |

A non-current static layer followed by an increased counter and continued
tracking can be a normal full-map refresh. Scan age measures the controller's
own subscription and cannot confirm the costmap processed that scan. Use
`/gseg` or the command logs to count individual brakes with the same reason.
The topic also retains the last `refit_reason`, `refit_xy_error` (m),
`refit_yaw_error` (signed rad) and `predicted_goal_error` (m). These
measure the corrected queue boundary against the old fit. The
`approach_speed_limit` and `approach_rotation_limit` fields show the
distance-based ceilings at the end of the executing arc. Both are zero
when no arc is acknowledged. Other limits can lower the actual command.

Rebuild and restart both publishers and subscribers after message changes.
For older bags, deserialize diagnostics with the recorded message definition
or use the action feedback, progress and command topics directly.

### Controller behavior

[Stage parameters](config/stage_segments.yaml) select a dedicated
[planner](src/precise_lattice.cpp) that distributes the lattice's grid
rounding offsets over path length, preserves pivot locations and rechecks
the padded footprint. If the shifted path touches an obstacle, it applies the
offsets over the first or the last 40 cm instead. It passes exact endpoints to the existing Stage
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
no interior pivot, the [smoothing pass](src/smooth_curve.hpp) averages
curvature over distance. It preserves the total turn and corrects the
endpoint by adjusting travel and the intermediate headings. This spreads
steering over the approach, including a final curve. When a repeated
endpoint specifies a final heading that the tight fit already reaches
with moving arcs, a second half-width smoothing pass eases the curvature
transition before timing. A fit containing an in-place turn at such an
endpoint keeps the original commands. The controller tries
progressively shorter smoothing windows if the wider turn does not fit.
It checks the serialized arcs against the original ordered path (up to
100 mm, capped by `max_deviation`) and the local footprint check. The score
counts commands and adds five periods for each wheel reversal or speed
drop exceeding 0.07 m/s in one command. A moving refit blends from the last
retained curvature over 20–60 cm where geometry permits.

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

### Final approach and refits

On the last driving leg, the segment server uses the remaining absolute
centreline travel along the fit. Both precise and rounded paths include
this slowdown in the timing pass, before commands enter the drive queue.
With the [launch settings](config/stage_segments.yaml), the linear limit
falls from 0.30 m/s at 35 cm to 0.05 m/s at 5 cm. The angular limit falls
from 1.15 to 0.30 rad/s over the same distance. The final 5 cm retain
these lower ceilings until braking to rest. A final pivot uses the lower
angular limit. Each 100 ms command accounts for travel through the end
of its period, so the measured slowdown can start slightly earlier.

| Startup parameter under `FollowPath` | Meaning |
| --- | --- |
| `goal_slowdown_distance` | Start of the linear taper in metres. Must exceed `goal_crawl_distance`. |
| `goal_crawl_distance` | Remaining travel in metres at the lower ceilings. |
| `goal_approach_speed` | Positive crawl speed ceiling in m/s, bounded by `max_vel`. |
| `goal_approach_rot_vel` | Positive final yaw rate ceiling in rad/s, bounded by `max_rot_vel`. |

Preview and execution use independent cursors over the same fitted commands.
At refill, the controller compares the projected queue endpoint with the
corresponding pose on the timed fit. It normally reuses the commands within
`FollowPath.refit_xy_threshold` (60 mm) and `FollowPath.refit_yaw_threshold`
(0.080 rad) if the transformed endpoint stays inside the goal position
tolerance. Errors accumulate against that same fit. During the first half
of the slowdown distance, it corrects earlier if both the position shift
and predicted miss exceed 40% of the goal tolerance and a bend remains
or the along-track error exceeds the same margin. A small sideways shift
alone can therefore leave a straight finish intact. The 10 mm corridor still
controls initial geometric fitting.

The segment server logs its configured speed limits at startup. Changing
motion limits requires reconfiguration. While active, it accepts live
changes to queue time, lead time and diagnostics.

When the corrected pose makes a reused fit unsafe, the controller tries a
fresh fit before declaring blockage. The queued footprint is checked on
every control cycle regardless of the thresholds. For larger errors the
controller normally corrects at the next refill. It can replace queued
motion early when position error exceeds the smaller of the goal tolerance
and maximum deviation. Each new fit blends the XY offset back to zero,
shortening the blend at a leg boundary. The original active leg remains
the reference for the maximum deviation check.

The segment server accepts up to `FollowPath.max_deviation` (0.15 m)
from the active path. Larger deviations cause a brake and action failure.
The segment server accepts arrival at rest with an empty queue, a completed
fit, XY error within `FollowPath.goal_xy_tolerance` (80 mm) and heading
error within `FollowPath.goal_yaw_tolerance` (3°). The internal
`segment_yaw_tolerance` remains 0.004 rad. These are startup settings.

Near the end of the last leg, a localization change can otherwise cause
the fitter to turn, drive a few millimetres and turn again on each refill.
On a fresh path `FollowPath.orientation_entry_distance` (30 mm, capped
by the XY tolerance) controls entry into heading correction. During the
last goal-tolerance length of an active approach, the controller can retain
the timed finish if the predicted endpoint stays within the XY tolerance.
During an active short recovery where exact arrival would require large
opposing turns, the tracker can substitute a checked tangent-connected
biarc ending within 40% of the position tolerance at the requested heading.
On nearly straight finishes it can use a single checked arc within that margin.
If the queue would overshoot but a feasible earlier stopping point is
already within tolerance, the controller requests a stop at that boundary.
At rest, the [tracker](src/fitted_tracker.hpp) checks the measured distance
and ordered progress before entering **Final orientation**. It commands
only a collision-checked shortest-angle pivot and checks the result at
rest. Once in this mode it accepts position changes up to the XY tolerance,
even across a brake. Beyond that radius the next stopped fit resumes
position correction. Resuming a scheduled pause during translation still
executes the interrupted drive, even for a cut near the goal. A new goal
starts with a fresh tracker.

Candidate footprint checks cover the first metre around the predicted
start. The controller checks the upcoming collision horizon on refill.

The controller pairs odometry and progress with identical timestamps.
It checks the remaining queued footprint every 40 ms with the latest local
costmap. Set the **scan source's** max_obstacle_height as well as the layer's.
The source defaults to zero on Lyrical, below Stage's 1 mm laser height.
On Lyrical a full map replacement marks the static layer non-current until
its next update, even for an identical grid. If only static layers are
pending, the controller tries to process the update before checking the
queued footprint. It waits up to 5 ms to acquire the costmap updater lock.
This bounds lock contention, not the processing time of the grid. A still
non-current costmap, stale observation layer or stale filter blocks motion.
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
turning below 0.04 m/s and a settled goal within tolerance. The test
integrates measured travel backwards from the stop and checks the slowdown
and final crawl separately. The tighter
precision checks in `check_navigation.py` remain in effect on its routes.

### Map refresh regression

Use a fresh isolated headless Stage launch on domain 42 with odometry drift
off. This test republishes the Stage map, injects a temporary occupied strip,
restores the original grid and shuts down navigation.

```bash
python3 src/arips_ros2/arips_controller/scripts/check_map_refresh.py
```

The first drive checks for brake commands and speed dips during periodic
full map replacements on a path with a repeated final position. The second
drive verifies a new obstacle in the queued path still stops the robot and
that clearing it allows the action to complete. The test also checks the
layer flags, scan age, forced refresh count and duration, and verifies that
a brake reason survives recovery and resets on the next goal.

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

Run the cruise regression on a fresh isolated launch to check that ten
alternating 25 mm localization shifts leave a straight cruise continuous.
It checks command links, a minimum 0.27 m/s in the middle and the final pose.

```bash
python3 src/arips_ros2/arips_controller/scripts/check_jumps.py --cruise
```

On a fresh launch, simulate map-frame progress running ahead of the wheels
with fifteen successive 10 mm shifts. The straight cruise must stay above
0.27 m/s with no steering corrections and finish inside goal tolerance.

```bash
python3 src/arips_ros2/arips_controller/scripts/check_jumps.py --bias
```

Run the following on a fresh Stage launch to brake the simulated drive
directly during cruise. The server must detect unexpected idle feedback,
discard outstanding commands and restart from the measured position.

```bash
python3 src/arips_ros2/arips_controller/scripts/check_jumps.py --idle
```

For a terminal regression, use another fresh isolated launch and run

```bash
python3 src/arips_ros2/arips_controller/scripts/check_jumps.py --terminal
```

This applies a synthetic 14 mm position offset that rotates with heading
during a 90° arrival. It bounds accumulated turning and checks the settled
pose. A separate short goal with a 15 mm residual must issue only pivots
toward the requested heading. Both tests run in Stage.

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
