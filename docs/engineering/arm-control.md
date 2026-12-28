# Arm control and ros2_control

- The SCARA arm's `tool0` points down. Keep the hardware clamp and
  [MoveIt joint limits](../../arips_moveit_config/config/joint_limits.yaml) for
  `joint_4` aligned (±2.0944 rad); the raw geometry URDF is not the authority
  for that clamp. Collision validity alone is not a joint-bounds check.
  For MoveIt Cartesian goals, constrain roll/pitch to the reachable vertical
  orientation. For fixed-yaw picks, solve that yaw before planning to joint
  goals if unconstrained yaw sampling causes unnecessary wrist rotation.
- On the newer Lyrical `ros2_control` API, hardware plugins use
  `on_export_state_interfaces()` / `on_export_command_interfaces()` and
  handles built from `InterfaceDescription`, not the old pointer-backed
  constructors. Pass controller parameter files to the controller spawners.
  For a single-interface command controller, use
  `forward_command_controller/ForwardCommandController` with `interface_name`.
  For motor diagnostics, use `state_interfaces_broadcaster` names and values
  topics instead of the removed `/dynamic_joint_states`. The STS hardware
  interface implementation lives in a separate workspace package.
- If `ros2_control_node` dies in `SCS::syncReadBegin()` right after the servo
  port opens, the STS driver build predates the initialization of its sync-read
  members (`SCS.h`). The crash depends on leftover heap contents, so an old
  build can work for weeks and then fail on every launch; update and rebuild
  `sts_hardware_interface` on the robot.
