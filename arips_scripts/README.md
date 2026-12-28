# ARIPS scripts

## Compare driven and commanded trajectories

```sh
ros2 run arips_scripts compare_trajectories
```

In RViz, use the child frame reported by `/odom` (typically
`arips_wheel_center`) as the fixed frame.
Add a **MarkerArray** display on `/trajectory_comparison` and set its
durability to **Transient Local** to receive the latest paths even if the
robot has already stopped. The measured odometry path is blue; the commanded
path is orange. Each line becomes visible after it has two points. Both
markers use the `/odom` child frame and timestamp; the marker pose
transforms the stored paths from the odometry parent frame into the child
frame without changing their history.

Enable the white TF path with the startup parameter `track_tf` (default
`false`).

```sh
ros2 run arips_scripts compare_trajectories --ros-args -p track_tf:=true
```

Use `map` as the RViz fixed frame to view the trace in map coordinates. The
node samples the latest TF from `map` to `arips_wheel_center` and stores its
planar positions directly in `map`. Tracking starts when the TF chain is
available, even without `/odom` messages. Localization corrections affect new
samples while earlier points retain their recorded map coordinates.

The commanded path starts at the first odometry pose and then integrates
`linear.x` and `angular.z` from `/cmd_vel` independently. Integration runs
on a 5 ms timer and uses elapsed ROS-clock time, so a delayed timer callback
doesn't lose motion. Commands are buffered and take effect `cmd_vel_delay`
seconds after receipt (default 0.05, or 50 ms). Until then, the simulation
continues using the previous command if it hasn't timed out. Each active
command is held until the next command takes effect or `cmd_vel_timeout`
(default 0.5 seconds) elapses from activation, whichever comes first.
Commands arriving every 300 ms therefore integrate continuously with the
default timeout. Set the parameter at startup to match the controller's timeout
if it differs:

```sh
ros2 run arips_scripts compare_trajectories --ros-args -p cmd_vel_timeout:=0.5
```

Change the delay while the node is running (use `0.0` to disable it):

```sh
ros2 param set /compare_trajectories cmd_vel_delay 0.05
```

Changing the delay reschedules buffered commands without rewriting the path
already integrated. Buffered commands whose new activation time has passed
take effect immediately, in receipt order.

The measured and commanded paths accumulate in the odometry parent frame for the
life of the node. On each path, including the TF trace, a new point is kept
once it is at least 2 cm from the last point on the same path,
or once that point is at least 100 ms old and the position differs by more
than 1 µm. This lets the paths reach their final positions after a stop
without adding duplicate stationary points. This affects visualization only:
command integration continues between stored points, including during turns in place.
