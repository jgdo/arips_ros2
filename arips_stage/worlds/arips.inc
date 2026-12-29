# World step, floorplan and robot models shared by all worlds.

# World step and /clock period in milliseconds.
interval_sim 10

define floorplan model
(
  color "gray30"
  boundary 1
  gui_nose 0
  gui_grid 0
  gui_outline 0
  gripper_return 0
  fiducial_return 0
  ranger_return 1
)

define arips_laser ranger
(
  update_interval 100
  # YDLidar X4: 360 deg fov, 0.235 - 12 m, ~530 samples at 10 Hz
  sensor
  (
    pose [0 0 0 0]
    size [0.07 0.07 0.05]
    range [0.235 12.0]
    fov 360.0
    samples 530
    color_rgba [0 0 1 0.15]
  )
)

define arips position
(
  # ModelPosition integrates one world step per update.
  update_interval 10
  drive "diff"
  color "gray50"
  gui_nose 1

  obstacle_return 1
  ranger_return 0.5
  blob_return 1
  fiducial_return 1

  # Drifting odometry: Stage integrates the commanded velocities with a
  # systematic scale error of up to +-2.5 % (linear and angular), drawn once
  # at startup. /odom and the odom -> arips_wheel_center TF drift away from
  # the ground truth; ground_truth_localizer corrects this via map -> odom.
  localization "odom"
  odom_error [0.05 0.0 0.0 0.05]

  # Limits of the real base (nav2 velocity_smoother): 0.4 m/s forward,
  # 0.2 m/s reverse, 1.2 rad/s, 0.5 m/s^2, 1.5 rad/s^2. Angles are in
  # degrees per (second, second squared) here.
  velocity_bounds [-0.2 0.4 0 0 0 0 -70 70]
  acceleration_bounds [-0.5 0.5 0 0 0 0 -86 86]

  # Robot shape: the footprint octagon of arips_launch/params/nav2.yaml
  # (0.42 m between parallel sides), but 0.01 m smaller on each side. Stage pins
  # a robot that touches a wall, the real one slips along it.
  # Block points are relative to the bounding box center; the octagon is
  # centered on base_link, which is 0.116 m behind arips_wheel_center (the
  # position model origin, i.e. the drive center), hence origin [-0.116 ...].
  size [0.40 0.40 0.165]
  origin [-0.116 0 0 0]
  # Keep child models in the robot frame so the laser z is independent of body height.
  stack_children 0
  block
  (
    points 8
    point[0] [0.200 -0.083]
    point[1] [0.200 0.083]
    point[2] [0.083 0.200]
    point[3] [-0.083 0.200]
    point[4] [-0.200 0.083]
    point[5] [-0.200 -0.083]
    point[6] [-0.083 -0.200]
    point[7] [0.083 -0.200]
    z [0 0.165]
  )
)
