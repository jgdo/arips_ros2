"""Conversions between NumPy RGB/mask arrays and sensor_msgs/Image messages."""

import numpy as np
from cv_bridge import CvBridge


_BRIDGE = CvBridge()


def rgb_to_image_msg(rgb, header=None):
    """Convert an HxWx3 uint8 RGB array to a sensor_msgs/Image (rgb8)."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.size == 0:
        raise ValueError(f'Expected non-empty HxWx3 RGB image, got shape {arr.shape}')
    msg = _BRIDGE.cv2_to_imgmsg(arr, encoding='rgb8')
    if header is not None:
        msg.header = header
    return msg


def image_msg_to_rgb(msg):
    """Convert a sensor_msgs/Image to a contiguous HxWx3 uint8 RGB array."""
    if msg.width == 0 or msg.height == 0 or not msg.data:
        raise ValueError('Image message is empty')
    rgb = _BRIDGE.imgmsg_to_cv2(msg, desired_encoding='rgb8')
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f'Expected 3-channel RGB image, got shape {rgb.shape}')
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def mask_to_image_msg(mask, header=None):
    """Convert an HxW bool (or binary) mask to a sensor_msgs/Image (mono8, 0 or 255)."""
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f'Expected non-empty HxW mask, got shape {arr.shape}')
    u8 = np.ascontiguousarray(np.where(arr, 255, 0).astype(np.uint8))
    msg = _BRIDGE.cv2_to_imgmsg(u8, encoding='mono8')
    if header is not None:
        msg.header = header
    return msg


def image_msg_to_mask(msg):
    """Convert a sensor_msgs/Image to an HxW bool mask (non-zero pixels are True)."""
    if msg.width == 0 or msg.height == 0 or not msg.data:
        raise ValueError('Mask message is empty')
    arr = _BRIDGE.imgmsg_to_cv2(msg, desired_encoding='mono8')
    if arr.ndim != 2:
        raise ValueError(f'Expected single-channel mask image, got shape {arr.shape}')
    return np.ascontiguousarray(arr > 0, dtype=bool)


def cloud_msg_to_point_image(msg):
    """Convert an organized sensor_msgs/PointCloud2 to HxWx3 float64 xyz, NaN = no depth."""
    if msg.height < 2:
        raise ValueError('The point cloud is not organized like an image')
    offsets = {field.name: field.offset for field in msg.fields if field.datatype == 7}  # FLOAT32
    if not {'x', 'y', 'z'} <= offsets.keys():
        raise ValueError('The point cloud has no float32 fields x, y and z')
    if len(msg.data) < msg.row_step * msg.height:
        raise ValueError('The point cloud data is incomplete')
    dtype = '>f4' if msg.is_bigendian else '<f4'
    points = np.stack([
        np.ndarray((msg.height, msg.width), dtype, msg.data, offsets[name],
                   (msg.row_step, msg.point_step)) for name in 'xyz'], axis=-1).astype(np.float64)
    points[~np.isfinite(points).all(axis=-1) | (points[..., 2] <= 0)] = np.nan
    return points
