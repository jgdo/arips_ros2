# arips_stage

Stage simulation of the ARIPS base in maps from `arips_maps`. `world` selects one:

| `world:=` | Walls | Navigation map |
| --- | --- | --- |
| `map_tuning` (default) | `map_tuning` | `map_tuning` |
| `lu` | `lu_5_okt_2026_lyrical` | `lu_5_okt_2026_lyrical` |
| `lu_gazebo` | `lu_gazebo_grid` | `lu_5_okt_2026_lyrical` |

In both `lu` worlds the robot starts in the booth. In `lu` the clutter of the SLAM
map is solid, in `lu_gazebo` it only exists in the map, as in Gazebo. All worlds
share the robot in [arips.inc](worlds/arips.inc).

The Stage launch generates its floorplan PNG from the installed
map on each launch. It puts the PNG next to a copy
of the built-in world file in a temporary directory and removes both at
shutdown. The floorplan is placed so Stage world coordinates match the map
frame. The robot body is the Nav2
footprint octagon from `arips_launch/params/nav2.yaml`, 1 cm smaller on each
side: Stage pins a robot that touches a wall, the real one slips. The base accepts
`geometry_msgs/msg/TwistStamped` on `/cmd_vel`.

The `cmd_vel_delay` node forwards each command unchanged, including stops,
to Stage on `/stage/cmd_vel_raw` 50 ms after receipt. The delay uses a steady
clock. Stage applies the command on its next simulation update. Publishing directly to
`/stage/cmd_vel_raw` bypasses the delay.

## GeoSegment motion

The normal Stage launch also accepts `arips_base_msgs/msg/GeoSegment` on
`/gseg`. The delay node forwards it to `/stage/gseg_raw` after the same
50 ms transport delay as `/cmd_vel`. Stage needs no battery lease. A new
velocity command, teleport or reset cancels the queued trajectory.

The local `stage_ros2` wrapper runs the ARIPS wheel planner in 1 ms
simulation ticks. Each world step uses the mean wheel velocities. The
local Stage library integrates that velocity as an arc with
`ModelPosition::SetArcSpeed`. Standard velocity commands still use
`SetSpeed`. The simulator scales segment speeds to fit the world's
linear and angular velocity bounds while preserving the requested
distances and angles. Allow extra time for braking and speed limits.

The queue holds 50 segments including the active one. Negative IDs are
unset. Link a command with `after_id` and `after_completion_fraction` to
replace the remainder at a wheel-distance fraction. A zero duration
schedules a stop there, or brakes immediately without a reference.
A missing or late reference also triggers braking.

`/gseg_progress` shares timestamps with `/odom`. It uses simulated wheel
travel, including when wheels spin against an obstacle. Check geometric
endpoints with `/ground_truth` in free space because `/odom` intentionally
drifts. Idle reports ID -1, progress 1 and zero remaining duration.

For an integration check, source the workspace and set `ROS_DOMAIN_ID=42`
in two shells on an isolated domain. Start a fresh world with
`ros2 launch arips_stage stage.launch.py gui:=false map:=false` and run
`python3 src/arips_ros2/arips_stage/scripts/check_segments.py` from the
workspace root in the other shell. This sends motion commands.

## Simulation timing

In [map_tuning.world](worlds/map_tuning.world), keep the position model's
`update_interval` equal to `interval_sim` (10 ms). Stage integrates one
world step of odometry per position update. Slowing the position model
would undercount distance.

The local `stage_ros2` wrapper publishes `/clock` every step. The
[launch file](launch/stage.launch.py) sets `odom_interval_ms` to 20 for
50 Hz `/odom`, `/ground_truth` and odometry TF. It sets `ranger_interval_ms`
to 100 to match the 10 Hz laser. These two parameters require the local
wrapper changes. Without them the wrapper publishes on every world step.

## TF tree

```
map -> odom -> arips_wheel_center -> base_link
                                 \-> laser
```

- `odom` → `arips_wheel_center` comes from Stage with odometry drift
  (`localization "odom"` in the world file).
- `map` → `odom` is published by `ground_truth_localizer` from Stage's
  `/ground_truth` pose and `/odom`, so the drift is corrected the way a
  global localization would. Publish a `geometry_msgs/msg/Vector3` (x, y in m,
  yaw in rad) on `/localization_error` to make this estimate wrong until the
  next message. The robot and its laser stay where they are, unlike with
  a teleport.
- `arips_wheel_center` → `base_link` is the same static transform as
  `startup.launch.py`.

The launch includes `arips_description/launch/display.launch.py` with its GUI
disabled. It publishes `/robot_description` and the model transforms below
`base_link` using simulation time. Stage only simulates the base, so RViz
shows movable joints at their default positions.

This package does not run AMCL or slam_toolbox.

## Dependencies

Clone and build the Stage library and the ROS 2 wrapper into the colcon
workspace (once):

```sh
cd <colcon_ws>/src
git clone --branch ros2 https://github.com/tuw-robotics/Stage.git
git clone --branch lyrical-devel https://github.com/tuw-robotics/stage_ros2.git
```

`Stage/package.xml` needs `<build_type>cmake</build_type>`. Headless
`stage_ros2` must pace `World::UpdateAll()` to `sim_interval`; without that
the simulation clock runs hundreds of times faster than wall time.

The Stage GUI can render before the first 100 ms laser update. In
`Stage/libstage/model_ranger.cc`, `ModelRanger::Sensor::Visualize` must
return before drawing if `ranges.size() < sample_count`. Without this
guard, GUI startup can segfault even when headless simulation works.
Rebuild the `stage` package after changing the renderer.

GeoSegment support requires the local Stage and stage_ros2 changes described
above. The upstream clones alone lack the arc integrator and segment handler.
Build the message package before the wrapper. From the workspace root, run

```sh
source /opt/ros/lyrical/setup.bash
colcon build --packages-select arips_base_msgs stage stage_ros2 arips_maps arips_description arips_stage
source install/setup.bash
```

## Launch

```sh
ros2 launch arips_stage stage.launch.py
```

Useful arguments:

- `gui:=false` — run Stage without its window
- `rviz:=true` — open the included RViz config
- `scan_topic:=/scan` — override the default laser topic for standalone Stage
- `map:=false` — skip `nav2_map_server`

The laser scan is published on `/dscan` in frame `laser`. `/odom` is the
drifting estimate; `/ground_truth` is the true pose in the `map` frame.

## Direct Nav2 goals

```sh
ros2 launch arips_controller tracking.launch.py
```

This starts Stage and the regular [Nav2 launch](../arips_launch/launch/nav2.launch.py)
with its [parameters](../arips_launch/params/nav2.yaml), simulation time and a
[tree without doors](config/navigate_to_pose_replanning.xml). It starts no
ARIPS action servers. With Stage already running, add `start_stage:=false`.
Keep the default `/dscan` topic so both costmaps receive the laser data. See
the [controller notes](../arips_controller/README.md#path-tracking-on-cmd_vel)
for replanning and for running the same tree on the robot.

The launch also enables `plan_preview`. While navigation is idle,
publish a `geometry_msgs/msg/PoseStamped` in the `map` frame to `/plan_goal`
to plan without driving. In RViz, add a Path display on `/planned_path`
with Transient Local durability to see the latest successful plan.

To test from the initial pose in `map_tuning`, send this goal in the corridor
from another terminal on the same ROS domain.

```sh
ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
    "{pose: {header: {frame_id: map}, pose: {position: {x: -1.4, y: 3.25}, orientation: {w: 1.0}}}}"
```

Run just one Nav2 instance per ROS domain. If the lifecycle manager reports
`Failed to change state for node` while the latest log of that node shows a
successful initialization, compare the process IDs in the launch logs. An
earlier failed launch can leave Nav2 processes running with the same lifecycle
service names. Stop them before retrying.

## Exporting the world bitmap

After sourcing the workspace, run the same conversion separately to inspect
the floorplan image.

```sh
python3 -m arips_stage.stage_bitmap \
    ../arips_maps/maps/map_tuning.pgm \
    /tmp/map_tuning_stage.png
```

The conversion marks PGM values up to and including 127 as occupied. It also
blackens two opposite corner pixels: Stage scales the bounding box of the black
pixels to the model size, so an empty border would shift all walls.

Stage compares grid cells for collisions and stops the robot up to two cells
before contact. In narrow places use a small `resolution` in the world file. At
0.01 m the robot got stuck with 15 mm of space, at 0.005 m from about 8 mm.
