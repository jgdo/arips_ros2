# arips_stage

Stage simulation of the ARIPS base in the `map_tuning` map from `arips_maps`.

The world bitmap is generated from `arips_maps/maps/map_tuning.pgm` and placed
so Stage world coordinates match the map frame. The robot body is the Nav2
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
that plans directly to the goal and replans once per second while following
the path. It starts no ARIPS action servers. Keep the default `/dscan` topic
so both costmaps receive the laser data.

To test from the initial pose in `map_tuning`, send a goal 0.45 m ahead
from another terminal on the same ROS domain.

```sh
ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
    "{pose: {header: {frame_id: map}, pose: {position: {x: -1.65, y: 3.4}, orientation: {w: 1.0}}}}"
```

## Regenerating the world bitmap

```sh
python3 scripts/generate_stage_bitmap.py \
    ../arips_maps/maps/map_tuning.pgm \
    worlds/map_tuning_stage.png
```

Stage treats pixels darker than 127 as occupied.
