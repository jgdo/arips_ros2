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
- **A simulated joint can run away at its velocity limit.** At full MoveIt speed an arm joint reaches
  the 1 rad/s of the URDF. In Gazebo it then sometimes ignored its position commands and turned on
  at 1 rad/s up to its end stop. The move failed with MoveIt error -6, often several times in a
  row from the same dock pose. It happened in 7 of 20 moves from the folded to the stereo pose at
  full speed. A delayed command is enough to reach the limit: slower
  moves make it rare, but at 60 % it still happened once while other programs loaded the computer. [grasping.launch.py](../../arips_gazebo/launch/grasping.launch.py) therefore sets
  `max_velocity_scaling: 0.6`, for the simulation only. Moves by others, such as the door actions,
  are not changed by this.
- **The simulated claw lost objects because its fingers ran into their velocity limit.** It looked like
  turning shook the cube out, but the cube also fell while the arm folded with the robot at rest.
  DART drops the servo of a joint while it is faster than its velocity limit (the likely reason for
  the runaway arm joints above, too). `gz_ros2_control` tells the mimicking finger to correct its error
  within one step (1/120 s), so 0.0083 rad of error already command the 1 rad/s of the URDF. Both
  fingers then turned on together at 1 rad/s without grip force. [sim.launch.py](../../arips_gazebo/launch/sim.launch.py)
  raises the limit of the two claw joints to 20 rad/s, for the simulation only.
- **An object still slips down in the simulated claw**, by about 0.5 to 1 mm at a time, several mm in
  20 s. Each time the gap between the fingers closes suddenly, as if a contact were missing for a step.
  `pick_depth` in [grasping.launch.py](../../arips_gazebo/launch/grasping.launch.py) therefore grips
  5 mm lower than before, which leaves more of the cube above the fingertips. With both changes the cube
  arrived in the claw in 8 of 8 drives, but had slipped by up to 14 mm. The fingertips came down
  to 13 mm above the table at the cube and 5 mm at the screwdriver, so do not grip much lower.
  Tried in one or two runs each without a better result: a stronger mimicking finger (0.3 Nm), five
  times the grip force, lighter fingers, fingers with more inertia, a friction of 2 instead of 1000,
  boxes as fingertips.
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
- **Reach at a table.** From the URDF and the MoveIt limits, with the default pre-grasp yaw and
  MoveIt's self-collision check, the arm reaches both stereo poses when the object is 0.04 to
  0.24 m in front of the robot front (straight ahead), or 0.01 to 0.23 m with the object 4.5 cm to
  the right. Being reachable is not enough. With the object 0.12 m straight ahead, 3 cm of position error
  leave a joint 2 degrees from its limit; 0.14 m ahead and 4.5 cm to the right leave 12 degrees. The
  arm motion is also shorter to the right. `standoff_object_distance` and `object_lateral_offset`
  follow from this. `dock_min_edge_distance` is smaller by the smallest gap to the table that was
  tested with Nav2 (4 cm); change both together.
- The two directions tried for the first stereo view (toward the robot and away from it) are enough.
  On a grid of 0.03 to 0.25 m ahead and 0.15 m to both sides, they work at every position where the
  pre-grasp pose itself is reachable, without changing the elbow side.
- **Reading a Nav2 costmap once.** The latched `/global_costmap/costmap` is the last *full* map;
  changes since then were only sent as updates. Use the service `/global_costmap/get_costmap`. Its
  stamp is always the current time, even when the costmap has stopped. A new message on
  `/global_costmap/published_footprint` shows that it is still being updated.
- The dock pose refuses unknown cells below the robot, because `DockAtEdge` does too.
- An object standing right at the edge interrupts the free edge when seen from the front. The dock
  pose joins both parts again. The table result still shows them separately.
- **The folded arm never reaches over a table.** With the joints of `door_grasp_folded`, arm, mast
  and Kinect stay at least 2 cm behind the robot front at every slider height (from the URDF
  meshes). **3 Drive and dock** therefore checks only the three rotary joints.
- **A successful `NavigateAndDock` does not mean docked**, without an edge it drives to the goal
  normally. The UI compares the robot pose with the edge afterwards. This uses the
  localization, so its error adds to the measured gap.
- **Closing the UI must cancel its goals.** The default signal handling of rclpy shuts ROS down
  first, and Nav2 would drive on. [app.py](../../object_grasping/object_grasping/app.py) handles
  the signals itself. Nothing cancels the drive if the process is killed.
- **Detecting from above.** In Gazebo the position error against the true cube is 3 to 4 mm at
  -90 degrees, compared to up to 8 mm in the search view. The stored position
  is the mean of all visible points, so its height differs by several millimetres between the views.
- **MoveIt stops within its goal tolerance.** `joint_goal_tolerance` (0.005) also applies to the
  slider in metres, so the tool ends up to 5 mm above or below the target.
- **Wrist camera in Gazebo.** gz uses the `<lens>` `<intrinsics>` of a camera for the rendering
  and for K, and `<projection>` for P, so unequal fx and fy work. The projected corners of the true
  cube are within 1.5 px of the image. `/wrist_cam/image_raw` and `/wrist_cam/image_rect` carry the
  same image. See [arips_sim.urdf.xacro](../../arips_gazebo/urdf/arips_sim.urdf.xacro).
- **Stereo needs texture in both image directions.** On the first simulated table (wood grain in one
  direction, plain green cube) most clouds were wrong: metres away, tilted, or with a flat cube. The
  table and cube textures now come from
  [generate_textures.py](../../arips_gazebo/scripts/generate_textures.py). A plain real table or
  object may do worse than the simulation.
- **A partly masked gripper breaks S2M2.** `xyz_stereo` finds the gripper by its missing image
  motion, which fails on parts of the plain simulated gripper. What was left pulled the disparity to
  zero. Masking all of it, or nothing (`blackout: false`, set in the simulation only), cured
  the textured pairs. A low epipolar residual (0.1 px) does not mean that the cloud is right.
- **The shape image uses absolute heights.** Stretched to the object's own height range, 1-2 mm of
  stereo error on a flat top filled the whole gray range, and the contour lost parts of the object.
  White is now the top, black 3 cm below it, and points below that do not count for the extent:
  a few floor points at the mask's border had shrunk the cube to 12 of 128 pixels.
- **Compare stereo offline with the raw images.** With the images of the compressed topic the
  same pair gave a very different cloud; with the raw ones and the same TF, exactly the live one.
- **Arm motion between the folded and the first stereo pose.** In Gazebo the claw stayed at least
  11 cm above the table and 8 cm from a 4 cm cube, in both directions. MoveIt does not know
  the table or objects on it, so nothing guarantees this for taller objects.
- **Gripping in Gazebo needs weak but not weightless fingers.** All values are in
  [arips_sim.urdf.xacro](../../arips_gazebo/urdf/arips_sim.urdf.xacro), the real robot's URDF does
  not change:
  - A joint without an effort limit has unlimited force. The mimicking finger went through the cube.
    More than 0.1 Nm on the driven finger, or a stronger mimicking one, often squeezed the cube out.
  - DART makes contacts softer the lighter a link is. The exported fingers weigh 0.02 g and sank into
    the cube until it dropped, so each gets 50 g of ballast.
  - That weight pulled the slider down, whose exported limit is 1 N. The real one is a screw drive that
    cannot be pushed down, so the simulated one gets 500 N.
  - Both fingers only have a force limit and no mechanical coupling (DART has no mimic constraint), so
    they swing sideways together and the cube wobbles. This is accepted.
- **Grip and claw position in Gazebo.** The empty claw closes to 0.00 rad, the 4 cm cube stops it at
  0.25 to 0.27 rad. Right after closing this does not prove a lasting grip: the cube was also lost while
  folding the arm or driving, so
  [skill_server.py](../../object_grasping/object_grasping/skill_server.py) reads the claw again
  after each step.
- **After an aborted arm motion the arm still moves for a moment.** The next MoveIt goal then failed
  with error -4 ("start point deviates from current robot state"), and the same goal worked a
  little later. The skill server therefore folds the arm a second time after 1 s.
- **Python signal handlers must not set a `threading.Event` that the main thread waits for.** The
  handler can interrupt `wait()` while it holds the lock of the event, and `set()` then blocks forever.
  This left an old skill server running next to the new one, and both executed every goal.
- **The gz CLI sometimes did not find the running world** ("No publishers on topic") for up to 30 s,
  while the simulation went on, on a computer with several network interfaces. This broke the scripts
  that reset the world. After starting the simulation with `GZ_IP=127.0.0.1` it did not happen
  again in 380 calls within 4 minutes. The CLI needs no setting.
