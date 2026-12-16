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
  for `/scan` and `/kinect/points2_filtered`, plus an inflation layer. When
  changing sensor mounts or voxel height, make sure sensor origins remain
  inside the voxel grid so clearing rays can be traced.
