# arips_stage

Stage simulation of the ARIPS base in the `map_tuning` map from `arips_maps`.

The Stage launch generates its floorplan PNG from the installed
`arips_maps/maps/map_tuning.pgm` on each launch. It puts the PNG next to a copy
of the built-in world file in a temporary directory and removes both at
shutdown. The floorplan is placed so Stage world coordinates match the map
frame. The robot body is the Nav2
footprint octagon from `arips_launch/params/nav2.yaml`. The base accepts
`geometry_msgs/msg/TwistStamped` on `/cmd_vel`.

The `cmd_vel_delay` node forwards each command unchanged, including stops,
to Stage on `/stage/cmd_vel_raw` 50 ms after receipt. The delay uses a steady
clock. Stage applies the command on its next simulation update. Publishing directly to
`/stage/cmd_vel_raw` bypasses the delay.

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
  global localization would.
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

Then, from the workspace root:

```sh
source /opt/ros/lyrical/setup.bash
colcon build --packages-select stage stage_ros2 arips_maps arips_description arips_stage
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

Start Stage as shown above. Leave it running and start Nav2 in a separate
terminal on the same ROS domain with `arips_launch` and its dependencies sourced.

```sh
ros2 launch arips_stage stage_nav2.launch.py
```

The [navigation-only launch](launch/stage_nav2.launch.py) uses the shared
[Nav2 parameters](../arips_launch/params/nav2.yaml) with simulation time.
It omits the ARIPS behavior tree plugins and selects a [Stage tree](config/navigate_to_pose.xml)
that computes one path at the start of each navigation goal and follows it
without replanning. It starts no ARIPS action servers. Keep the default
`/dscan` topic so both costmaps receive the laser data.

The Stage Nav2 launch also enables `plan_preview`. While navigation is idle,
publish a `geometry_msgs/msg/PoseStamped` in the `map` frame to `/plan_goal`
to plan without driving. In RViz, add a Path display on `/planned_path`
with Transient Local durability to see the latest successful plan.

To test from the initial pose in `map_tuning`, send this goal in the corridor
from another terminal on the same ROS domain.

```sh
ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
    "{pose: {header: {frame_id: map}, pose: {position: {x: -1.4, y: 3.25}, orientation: {w: 1.0}}}}"
```

## Running the Stage navigation behavior on the robot

`ros2 launch arips_stage real_nav2.launch.py` uses the same behavior tree
with wall time and the robot's existing localization and sensor inputs. Build
and source the current `arips_launch` overlay first. It installs both
`plan_preview` and the controller's `arips_launch::RotationPathHandler` plugin.

Run just one Nav2 instance on the robot's ROS domain. If the lifecycle manager
reports `Failed to change state for node: controller_server` while the latest
controller log shows successful plugin initialization, compare the process IDs
in the launch logs. An earlier failed launch can leave Nav2 processes running
with the same lifecycle service names. Stop the processes from the failed
launch before retrying.

## Exporting the world bitmap

After sourcing the workspace, run the same conversion separately to inspect
the floorplan image.

```sh
python3 -m arips_stage.stage_bitmap \
    ../arips_maps/maps/map_tuning.pgm \
    /tmp/map_tuning_stage.png
```

The conversion marks PGM values up to and including 127 as occupied.
