# Controller timer stamp.
std_msgs/Header header
string state
# Arcs still tracked by the controller, including the executing arc.
uint32 queued_arcs
# Remaining nominal duration at the last acknowledged progress (s).
float64 queue_remaining
# The acknowledged arc, or -1 when no tracked arc is executing.
int32 executing_id -1
float64 completion_fraction
# Nominal command for the acknowledged arc (m/s and rad/s).
float64 linear_velocity
float64 angular_velocity
# Steady-clock milliseconds. Interval is zero on the first enabled cycle.
float64 cycle_interval_ms
float64 controller_duration_ms
float64 preview_duration_ms
# Named local costmap plugins at tick start, before any forced refresh.
# False if the corresponding plugin is absent.
bool static_layer_current
bool obstacle_layer_current
bool inflation_layer_current
# Steady-clock duration of the most recent controller-forced updateMap()
# call, excluding lock wait. Zero before the first call.
float64 costmap_update_duration_ms
# Controller-forced updateMap() calls since configuration, including this tick.
uint64 costmap_refresh_count
# Timer stamp minus latest received /dscan header stamp (seconds).
# -1 before first scan. This does not imply costmap ingestion.
float64 last_scan_age -1.0
# Last immediate brake command reason, retained through idle and cleared
# on acceptance of the next controller goal. Empty until a brake is sent.
string brake_reason
# Last refit during this goal and its predicted queue-tail errors (m, rad, m).
string refit_reason
float64 refit_xy_error
float64 refit_yaw_error
float64 predicted_goal_error
# Distance-based ceilings at the executing arc (m/s, rad/s), zero when idle.
float64 approach_speed_limit
float64 approach_rotation_limit
