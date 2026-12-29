# arips_controller

## Path tracking on /cmd_vel

The [tracking controller](src/tracking_controller.cpp) plans smooth geometry
once per goal and steers along it with feedback at 25 Hz. It is the
`FollowPath` server of the regular navigation, including drives around doors.
The GeoSegment queue below remains available as a fallback. Run only one
navigation launch at a time.

On the robot, with map, localization, odometry fusion, lidar, the serial
bridge and the door action servers running, and no other navigation stack:

```bash
ros2 launch arips_launch nav2.launch.py
```

[tracking.launch.py](launch/tracking.launch.py) starts the same nodes and
parameters with a behavior tree without doors, so it needs no door servers.
It also starts Stage by default. On the robot, add `use_sim_time:=false`. In
Stage, use `gui:=false rviz:=true` as needed.

Both launches plan once per goal, and again only when an obstacle blocks the
route, at most five times. If there is no way around, they try for two more
seconds, then the goal fails. If the first plan of a drive fails, they clear
the global costmap, wait 500 ms and plan once more before giving up. `tracking.launch.py behavior:=navigate_to_pose`
never plans again.

The controller's `goal_xy_tolerance` and `goal_yaw_tolerance` decide about
arrival. It ignores `goal_checker_id`.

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
- Close to obstacles on any side the robot slows down, whether or not they are on
  the path. If the nearest one in the local costmap is within
  `near_obstacle_distance` (30 cm) of `base_link`, the limit is
  `near_obstacle_speed` (0.1 m/s). It rises linearly to `max_vel` at
  `clear_obstacle_distance` (40 cm). `max_rot_vel` is scaled by the same factor.
  The `limiter` in the diagnostics is then `near obstacle`.
- The robot stops `obstacle_margin` (10 cm) before contact. The planner
  rejects an occupied start, and the global costmap is coarser and has a
  larger footprint than the local one.
- The local footprint is 1 cm smaller on each side than the robot, because
  lightly touching a wall is harmless. Where only the padding around it touches
  an obstacle, the robot drives at `tight_speed`. If the footprint already
  overlaps an obstacle, only motion that increases the overlap is stopped.
- Where the lidar sees an obstacle on the next 0.6 m of the path, the controller
  drives up to `max_sidestep` (4 cm) beside it. This covers small localization
  errors in narrow passages.
- Both costmaps also take obstacles from the
  [Kinect filter](../arips_launch/launch/pcl_filter.launch.py), between 0.25
  and 1.5 m high and up to 3 m away. They are forgotten 5 s after they were
  last seen. Without the Kinect, navigation uses the lidar alone.
- The lidar removes map obstacles it sees through, for example furniture that
  has moved, unless it sees an obstacle within 10 cm
  (only for the planner, see `keep_distance`). They return after 60 s
  out of view. The Kinect never removes map obstacles.
- Door edges from `/semantic_map` always stay obstacles, so no path leads
  through a doorway, even with the door open. The door actions of
  `nav2.launch.py` drive through it. Without that topic there are no door
  edges, and nothing warns about it.
- If the goal is occupied, the planner moves it to the nearest free position
  within `nearest_free_goal_distance` (10 cm) with the same heading and logs
  the distance. If there is none, planning fails. A free goal in a narrow
  passage moves the same way if no path to it is found within 2 s.
- If the start is occupied, for example after a localization shift, the plan
  begins at the nearest free position within 5 cm.
- Another publisher on `/cmd_vel` aborts the goal unless it is paused with
  `/arips_controller/set_paused`. Zero commands during the first 0.5 s of a
  goal are ignored, because the velocity smoother still sends them after a
  door action. Single-arc stepping is not available.

### Tuning

Parameters are in [nav2.yaml](../arips_launch/params/nav2.yaml) and are read again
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
`jumps`, `controls`, `obstacle`, `map_clearing`, `early`, `kinect`, `kinect_close`, `recovery` and `decay` (a
synthetic Kinect cloud) and `load` (CPU time with and without that cloud). To run several at once on the same
domain, start each launch and check pair in its own network namespace
(`unshare -rn`, bring up `lo`) with `FASTDDS_BUILTIN_TRANSPORTS=UDPv4`.

The parts `booth`, `booth_jumps`, `booth_hard` and `booth_obstacle` drive into and
out of a narrow dead end. They need `world:=lu` (map clutter is solid) or
`world:=lu_gazebo` (walls as in Gazebo) and the same `--world`. `--seed` and
`--runs` select the runs. `booth_jumps` shifts the pose estimate by 1 to 3 cm
about once per second. `booth_hard` (4 cm, 3 degrees) is not expected to pass
completely, but must not push into a wall.

The [unit tests](test/test_path_tracker.cpp) add a base with a 10% wheel
scale error, which Stage does not simulate.

## Docking at a table

Send a normal `/navigate_to_pose` goal with `behavior_tree: NavigateAndDock`, or use the
**Dock at pose** tool in RViz. The goal is the wanted pose of `arips_wheel_center` at the edge:

```bash
ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
    "{behavior_tree: NavigateAndDock, pose: {header: {frame_id: map}, pose: {position: {x: -0.55, y: -0.62}, orientation: {w: 1.0}}}}"
```

The robot front ends at the edge, perpendicular to it, and may touch it lightly. The goal gives the
place along the edge, and its heading may be off by up to 20 degrees. Without an edge within 15 cm of
the robot front at the goal, it drives to the goal normally. The arm must be folded. Send
the next goal as usual: the main tree first backs away by 20 cm.

The [behavior tree](../arips_launch/behavior_trees/navigate_and_dock.xml) drives to a point 0.30 m
behind the goal, asks `/get_dock_start_pose` for the exact start in front of the edge and
runs `/dock_at_edge`. Both belong to the tracking controller, which also reads the parameters
`DockAtEdge.*` in [nav2.yaml](../arips_launch/params/nav2.yaml) for every goal.

- The [edge](src/dock_edge.hpp) is a line through the nearest lidar and Kinect points, in the odometry
  frame. The nearer one of the two sensors counts, so a tabletop is found before its legs.
- From `snapshot_distance` (5 cm) on, the controller uses only the stored edge and costmap, because
  the sensors lose the obstacle there.
- There is no contact detection. If the robot does not arrive within 1 s after the expected time, it
  stops, and fails if more than 2 cm are left.
- The outline of the base is what docks. It is only 21 cm high, so it reaches below an open
  tabletop without touching it. The mast then stays 6 cm away from the edge.
- `FollowPath` and `DockAtEdge` goals are rejected while the other one runs.

To test in Stage, start `tracking.launch.py gui:=false rviz:=false world:=lu_gazebo` afresh for each part of
[check_docking.py](scripts/check_docking.py): `angles1`, `angles2`, `controls`, `jumps`, `kinect` and
`kinect_lost`. In Gazebo, [check_docking.py](../arips_gazebo/scripts/check_docking.py) sends goals to the
whole navigation and measures the true gap at the table of the `lu` world.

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

This pipeline sends `/gseg` directly. Base power management remains external. Hardware motion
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
controller and the BT navigator. Use **Navigate to pose** in RViz or send a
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
For interactive stepping, pause and send a **Navigate to pose** goal. While paused,
the display recomputes from the current pose without issuing commands.
Step runs the selected count and refreshes the prediction. Replanning,
new obstacles and changed progress can alter the predicted sequence.

### View GeoSegment diagnostics

The Stage RViz configuration opens **Arips Controller Debugging** with
`rviz:=true`. The panel switches to GeoSegment diagnostics when it discovers
the segment server's publisher. It updates while the controller is active,
including while idle or paused. During a **Navigate to pose** goal, the panel shows the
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
standard `FollowPath` action.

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
