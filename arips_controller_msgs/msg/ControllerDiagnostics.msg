# Cycle stamp and robot base frame. Commands precede smoothing and the velocity gate.
std_msgs/Header header
bool command_valid
string linear_velocity_limiter
# True if any sampled center exceeded close_obstacle_cost_threshold this cycle.
bool collision_proximity
bool close_lookahead_active
# Selected pursuit distance and straight-line distance to the actual target (m).
# Both are zero when no target was computed.
float64 lookahead_distance
float64 target_distance
uint32 collision_retries
uint32 simulation_samples
# Signed command in m/s and rad/s. Invalid cycles report zero.
float64 linear_velocity
float64 angular_velocity
# Magnitude in m/s^2.
float64 centrifugal_acceleration
# Distance along the active drive segment and stopping distance from odometry (m).
float64 segment_remaining
float64 stopping_distance
# Steady-clock milliseconds. Interval is zero on the first cycle after reset.
float64 cycle_interval_ms
float64 tf_duration_ms
float64 costmap_lock_wait_ms
float64 simulation_duration_ms
# Path and marker construction and publication.
float64 publish_duration_ms
# Plugin entry through diagnostics preparation, excluding this message's own send.
float64 controller_duration_ms
