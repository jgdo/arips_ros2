# ARIPS base messages

Build from the colcon workspace with
`colcon build --packages-select arips_base_msgs arips_serial_bridge`.
Source the workspace before starting the serial bridge. The Due advertises
`gseg` and publishes `gseg_progress` alongside `wheel_odom`. The bridge
resolves message types at runtime and retains up to 50 incoming segments.

[GeoSegment](msg/GeoSegment.msg) specifies linear m/s and angular rad/s.
The product with nominal duration defines the arc. Queue independent
segments with negative after_id. A linked segment cuts the referenced
arc at the requested fraction of its original wheel travel and replaces
its successors. A zero duration requests a stop at that cut, or an
immediate stop without a reference. A streamed cmd_vel clears the queue.

[GeoSegmentProgress](msg/GeoSegmentProgress.msg) reports an ID, fraction
and nominal time remaining to the cut. For anonymous motion the ID is -1.
Idle has ID -1, fraction 1 and zero time remaining. Use header stamps to
pair progress with wheel odometry. Run the firmware repository's
`test/ros_geo_segment.py` with a dedicated bridge on an isolated ROS domain
and the base secured with its wheels clear. This test drives the motors.
