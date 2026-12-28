# Named pose on the map that the robot can drive to.
string[] names # at least one. The first is the main name, the others are aliases. Unique in the map, ignoring case.
Point2D position # of arips_wheel_center
float64 yaw_deg # heading, ccw from the x axis of the map
