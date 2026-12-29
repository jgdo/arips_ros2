# Controller timer stamp.
std_msgs/Header header
string state
# What currently holds the speed down. "path" is the planned speed profile.
string limiter
# Reason the last goal ended or motion was held. Cleared by the next goal.
string stop_reason
# Active leg of the reference path, travel left to the goal (m).
uint32 leg
float64 remaining
# Error of the steered pose to the reference (m, left positive, and rad).
float64 lateral_error
float64 heading_error
# Localization shift still being fed into the steering (m, m, rad).
float64 correction_x
float64 correction_y
float64 correction_yaw
# Straight distance from the measured pose to the goal (m).
float64 goal_distance
# Physical velocity requested, before wheel scaling (m/s, rad/s).
float64 linear_velocity
float64 angular_velocity
# Planned speed at this place, including the limit close to obstacles, and the faster-wheel cap from obstacles (m/s).
float64 planned_speed
float64 obstacle_speed_cap
# Travel to the first obstacle on the route within the local costmap (m), or -1.
float64 route_contact_distance -1.0
# Real distance divided by encoder distance, and straight stretches used.
float64 wheel_scale
uint64 wheel_scale_samples
bool wheel_slip
# Age of the pose sample and time since the costmap was last current (s).
float64 pose_age
float64 costmap_stale_time
# Steady-clock milliseconds.
float64 cycle_interval_ms
float64 controller_duration_ms
# Named local costmap plugins at tick start. False if absent.
bool static_layer_current
bool obstacle_layer_current
bool inflation_layer_current
