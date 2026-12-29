# Object grasping

- [Object grasping](../../object_grasping/README.md) runs SAM3-LiteText detection
  and CCMP cross-view matching as separate services; the UI owns depth
  projection and robot execution. See
  [the service tests](../../object_grasping/test/test_services.py) for the
  interface. [SAM3 inference](../../object_grasping/object_grasping/segmentation.py)
  uses bfloat16 for CUDA image inputs and weights; CPU uses float32.
  [CCMP](../../object_grasping/object_grasping/correspondence.py) defaults to
  inference without test-time training, which can add substantial latency
  and memory use. Review the package setup script before running it to fetch
  a single weight file; full setup also changes Python dependencies.
- [Shape grasping](../../object_grasping/object_grasping/shape_grasp.py) projects
  mask-filtered points to the `tool0` XY plane. The highest point wins when
  projections share a pixel (smallest Z because `tool0` +Z points down).
  Candidate scoring can compare reachable joint branches to the current
  arm position; do not score the prismatic slider in revolute degrees.
  Run the package's isolated tests before relying on changes to projection,
  grasp ranking, or stop behavior.
- **A simulated joint can stick at its limit.** Once `kinect_joint` in Gazebo had reached
  -1.5708 rad, its lower limit in the URDF, it ignored all further commands until the
  simulation was restarted. The real Kinect does reach -90 degrees. Only the
  [simulation](../../arips_gazebo/urdf/arips_sim.urdf.xacro) therefore widens the limit,
  through the xacro argument `kinect_lower_limit`. Commands must stay above the widened limit.
- Detection of the cube in the `lu` world is checked from the poses of
  [sample_grasp_poses.py](../../arips_gazebo/scripts/sample_grasp_poses.py). The measured xy
  position is the mean of the visible surface points, so it lies up to about 1 cm from
  the cube center, usually towards the camera.
- **Table edges** come from [table.py](../../object_grasping/object_grasping/table.py), which has
  no ROS dependency. Points on the front face just below the top are within the plane
  tolerance; counting them as surface moved the edge outwards by more than 1 cm at a
  distance. The edge is therefore placed between the view rays of the last table pixel and
  the first lower pixel. An edge at the border of the depth image is `unknown`, never `free`.
- The table is checked in Gazebo and with synthetic scenes only. No recording from the real
  Kinect shows a table yet. On a recorded cloud of the robot's own base plate, only part of
  the plate was found, with about 5 degrees of tilt, although the floor in the same cloud
  was level to 0.5 degrees. Check a real table before relying on the edges.
- Gazebo markers sent to the `/marker_array` service by
  [show_markers.py](../../arips_gazebo/scripts/show_markers.py) appear in the GUI but not in
  the simulated camera images.
