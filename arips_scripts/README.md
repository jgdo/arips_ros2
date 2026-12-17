# ARIPS scripts

## Compare driven and commanded trajectories

```sh
ros2 run arips_scripts compare_trajectories
```

In RViz, use `odom` (or the frame reported by `/odom`) as the fixed frame.
Add a **MarkerArray** display on `/trajectory_comparison` and set its
durability to **Transient Local** to receive the latest paths even if the
robot has already stopped. The measured odometry path is blue; the commanded
path is orange. Each line becomes visible after it has two points.

The commanded path starts at the first odometry pose and then integrates
`linear.x` and `angular.z` from `/cmd_vel` independently. Integration runs
on a 5 ms timer and uses elapsed ROS-clock time, so a delayed timer callback
doesn't lose motion. The most recently received command is held until the next
command or `cmd_vel_timeout` (default 0.5 seconds), whichever comes first.
Commands arriving every 300 ms therefore integrate continuously with the
default timeout. Set the parameter at startup to match the controller's timeout
if it differs:

```sh
ros2 run arips_scripts compare_trajectories --ros-args -p cmd_vel_timeout:=0.5
```

Both paths accumulate in the odometry frame for the life of the node. A new
point is kept only if its planar distance from the last stored point on the
same path is at least 2 cm. This affects visualization only: command
integration continues between stored points, including during turns in place.
