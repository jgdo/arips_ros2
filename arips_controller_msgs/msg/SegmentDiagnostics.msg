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
