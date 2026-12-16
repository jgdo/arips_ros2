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
- [Nav2's local costmap](../../arips_launch/params/nav2.yaml) uses a voxel layer
  for lidar and Kinect observations, plus an inflation layer. When
  changing sensor mounts or voxel height, make sure sensor origins remain
  inside the voxel grid so clearing rays can be traced.
- [Nav2 launch](../../arips_launch/launch/nav2.launch.py) converts the local
  voxel grid to RViz markers on `/local_costmap/voxel_markers`. Custom Nav2
  parameter files need `voxel_layer.publish_voxel_map: true` on the local
  costmap for the marker node to receive data.
