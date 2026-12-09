# One detected object instance in image coordinates.
sensor_msgs/Image mask   # mono8 binary mask (0 = background, 255 = object), same size as input image
BoundingBox2D bbox       # bounding box in pixel coordinates
float32 score            # detection confidence score
