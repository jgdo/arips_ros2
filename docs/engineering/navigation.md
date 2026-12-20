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
  colcon build --packages-select spatio_temporal_voxel_layer
  source install/setup.bash
  ```

  [Deployment](../../deploy.sh) syncs the upstream source into the robot
  workspace. Build `spatio_temporal_voxel_layer` there and source that
  overlay before restarting Nav2; syncing alone does not update the plugin.
