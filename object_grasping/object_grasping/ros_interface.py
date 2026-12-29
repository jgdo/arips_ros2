"""ROS side of the object grasping UI: cameras, depth, TF, pose output and MoveIt arm moves.

All blocking methods (grab_depth, lookup, move_*, capture_wrist) are meant to be called from a
worker thread while the node is spun by an executor in another thread.
"""

import json
import math
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import cv2
import numpy as np
from action_msgs.msg import GoalStatus
from arips_object_grasping_msgs.srv import DetectObject, MatchCorrespondence
from cv_bridge import CvBridge
from geometry_msgs.msg import PolygonStamped, PoseStamped
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes
from moveit_msgs.srv import GetPositionIK, GetStateValidity
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import GetCostmap
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState, PointCloud2
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Empty
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from object_grasping.correspondence import Correspondence
from object_grasping.geometry import depth_to_meters, quaternion_to_matrix
from object_grasping.msg_utils import (
    cloud_msg_to_point_image, image_msg_to_mask, mask_to_image_msg, rgb_to_image_msg)
from object_grasping.scara_ik import ScaraKinematics, elbow_sign_of
from object_grasping.segmentation import Segmentation
from object_grasping.table import FREE, Costmap, depth_to_point_image


class RosError(Exception):
    pass


class IkError(RosError):
    pass


class StopRequested(Exception):
    pass


class StopToken:
    """One job's stop request, serialized with dispatch of new motion commands."""

    def __init__(self):
        self._event = threading.Event()
        self._lock = threading.Lock()

    def request(self):
        with self._lock:
            self._event.set()

    @property
    def requested(self):
        return self._event.is_set()

    def check(self):
        if self.requested:
            raise StopRequested('Stopped')

    def wait(self, seconds):
        if self._event.wait(seconds):
            self.check()

    def dispatch(self, command, *args):
        with self._lock:
            self.check()
            return command(*args)


def check_stop(stop):
    if stop is not None:
        stop.check()


@dataclass
class Frame:
    image: np.ndarray  # HxWx3 uint8 RGB
    header: object
    received: float  # time.monotonic() at reception


def parse_group_states(srdf_xml):
    """Return {state name: (group, {joint: value})} of all group states in an SRDF."""
    states = {}
    for state in ET.fromstring(srdf_xml).iter('group_state'):
        joints = {j.get('name'): float(j.get('value')) for j in state.iter('joint')}
        states[state.get('name')] = (state.get('group'), joints)
    return states


def tool_down_quaternion(yaw):
    """Quaternion (x, y, z, w) of a tool frame whose z axis points down, rotated by yaw."""
    return (math.cos(yaw / 2.0), math.sin(yaw / 2.0), 0.0, 0.0)


def tool_down_offset(yaw, offset):
    """Base frame vector of offset (xyz) given in a tool_down_quaternion(yaw) frame."""
    return quaternion_to_matrix(*tool_down_quaternion(yaw)) @ np.asarray(offset, dtype=float)


def decode_compressed(msg):
    bgr = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RosError(f'Cannot decode compressed image ({msg.format})')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class _LatestCompressed:
    """Keeps the newest compressed message of a topic and decodes it on demand."""

    def __init__(self):
        self._lock = threading.Condition()
        self._msg = None
        self._received = 0.0
        self._seq = 0
        self._decoded = None

    def put(self, msg):
        with self._lock:
            self._msg, self._received = msg, time.monotonic()
            self._seq += 1
            self._lock.notify_all()

    @property
    def seq(self):
        return self._seq

    def latest(self):
        with self._lock:
            msg, received, seq = self._msg, self._received, self._seq
        if msg is None:
            return None
        if self._decoded is None or self._decoded[0] != seq:
            self._decoded = (seq, Frame(decode_compressed(msg), msg.header, received))
        return self._decoded[1]

    def wait_received_after(self, t, timeout):
        return self._wait_until(lambda: self._received >= t, timeout)

    def wait_taken_after(self, stamp, timeout):
        """Newest frame once its header stamp is later than stamp, None on timeout."""
        after = Time.from_msg(stamp)
        return self._wait_until(lambda: Time.from_msg(self._msg.header.stamp) > after, timeout)

    def _wait_until(self, ready, timeout):
        deadline = time.monotonic() + timeout
        with self._lock:
            while self._msg is None or not ready():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._lock.wait(remaining)
        return self.latest()


class GraspNode(Node):
    def __init__(self):
        super().__init__('object_grasping')
        self.declare_parameters(namespace='', parameters=[
            ('kinect_image_topic', '/kinect/rgb/image_raw/compressed'),
            ('kinect_depth_topic', '/kinect/depth_to_rgb/image_raw'),
            ('kinect_info_topic', '/kinect/depth_to_rgb/camera_info'),
            # Full view of the depth camera for finding the table: 'cloud' (organized points,
            # lens distortion already handled) or 'depth' (undistorted depth image and info)
            ('table_source', 'cloud'),
            ('table_cloud_topic', '/kinect/points2'),
            ('table_depth_topic', '/kinect/depth/image_raw'),
            ('table_info_topic', '/kinect/depth/camera_info'),
            # must be rectified: grasp pixels are turned into rays with the info's P matrix
            ('wrist_image_topic', '/wrist_cam/image_rect/compressed'),
            ('wrist_info_topic', '/wrist_cam/camera_info'),
            ('stereo_first_service', '/trigger_first'),
            ('stereo_second_service', '/trigger_second'),
            ('stereo_cloud_topic', '/stereo/points'),
            # first stereo view: pre-grasp shifted along the tool y axis
            ('stereo_offset', 0.05),
            ('stereo_timeout_s', 3.0),
            # pause between reaching a stereo view and calling its trigger service
            ('stereo_settle_s', 1.0),
            ('pick_radius', 0.02),
            ('claw_command_topic', '/claw_forward_position_controller/commands'),
            ('claw_joint', 'joint_claw_active'),
            ('claw_open', 0.4),
            ('claw_closed', 0.0),
            ('claw_timeout_s', 3.0),
            ('kinect_command_topic', '/kinect_forward_position_controller/commands'),
            ('kinect_joint', 'kinect_joint'),
            # Kinect tilt [rad], negative looks down: 45 deg to search for objects, straight
            # down (the joint limit) when docked at a table
            ('search_tilt', -math.pi / 4.0),
            ('docked_tilt', -math.pi / 2.0),
            ('tilt_tolerance', 0.03),
            ('tilt_timeout_s', 5.0),
            # tool heights relative to the pick pose: approach/retreat above, grasp below
            ('pick_approach', 0.03),
            ('pick_depth', 0.01),
            ('base_frame', 'base_link'),
            ('tool_frame', 'tool0'),
            ('map_frame', 'map'),
            ('odom_frame', 'odom'),
            ('robot_frame', 'arips_wheel_center'),  # of navigation goals
            # Robot outline around robot_frame, without padding, as in the global costmap of
            # nav2.yaml
            ('footprint', '[[0.094, -0.087], [0.094, 0.087], [-0.029, 0.210], [-0.203, 0.210], '
                          '[-0.326, 0.087], [-0.326, -0.087], [-0.203, -0.210], '
                          '[-0.029, -0.210]]'),
            ('costmap_service', '/global_costmap/get_costmap'),
            # published with every costmap update
            ('costmap_footprint_topic', '/global_costmap/published_footprint'),
            ('costmap_timeout_s', 3.0),
            # Object to table edge. From dock_min_edge_distance on, the robot front goes to the
            # edge. For a closer object the robot stops with it standoff_object_distance in
            # front of the robot. The difference of both is the smallest gap to the edge, 4 cm
            # is tested with Nav2. The arm reaches both stereo poses from 0.01 to 0.23 m.
            ('dock_min_edge_distance', 0.10),
            ('standoff_object_distance', 0.14),
            ('max_edge_distance', 0.20),
            # Wanted y of the object in base_link: the arm has more room on the right side. The
            # end of the edge or an obstacle can give another value.
            ('object_lateral_offset', -0.045),
            ('navigate_action', '/navigate_to_pose'),
            ('dock_behavior_tree', 'NavigateAndDock'),
            ('drive_timeout_s', 180.0),
            # Detect again searches this far [m] to each side of the stored object position
            ('redetect_window', 0.30),
            # joint_2 to joint_4 against reset_state [rad]. The slider may have any height:
            # the folded arm stays inside the footprint and does not reach over a table.
            ('folded_tolerance', 0.1),
            # larger changes of the map pose since Find table need a new detection
            ('max_moved_distance', 0.02),
            ('max_moved_angle', math.radians(2.0)),
            ('move_group_action', '/move_action'),
            ('move_group_node', '/move_group'),
            ('compute_ik_service', '/compute_ik'),
            ('state_validity_service', '/check_state_validity'),
            ('urdf_topic', '/robot_description'),
            ('srdf_topic', '/robot_description_semantic'),
            ('planning_group', 'arm'),
            ('arm_joints', ['joint_slider', 'joint_2', 'joint_3', 'joint_4']),
            ('elbow_joint', 'joint_3'),
            ('reset_state', 'door_grasp_folded'),
            ('reset_slider', 0.86),
            ('slider_joint', 'joint_slider'),
            ('joint_goal_tolerance', 0.005),
            # tool0 +x pointing along base_link -y (to the right of the robot), +z down
            ('pregrasp_yaw', -math.pi / 2.0),
            ('planning_time_s', 5.0),
            ('planning_attempts', 5),
            ('max_velocity_scaling', 1.0),
            ('max_acceleration_scaling', 1.0),
            ('execution_timeout_s', 60.0),
            ('server_wait_timeout_s', 5.0),
            ('tf_timeout_s', 1.0),
            ('kinect_timeout_s', 3.0),
            ('depth_timeout_s', 3.0),
            ('wrist_timeout_s', 3.0),
            ('z_percentile', 95.0),
            ('pregrasp_offset', 0.10),
            # lowest pre-grasp height above the object allowed when the requested
            # pre-grasp is unreachable only because of the joint_slider limit
            ('pregrasp_min_offset', 0.05),
            ('detect_object_service', '/detect_object'),
            ('match_correspondence_service', '/match_correspondence'),
            ('detect_timeout_s', 30.0),
            ('correspondence_timeout_s', 60.0),
            ('grasp_cnn_repo', 'Zainulabedin1/cornell-grasp-detection'),
            ('grasp_cnn_revision', '2244a04871ea83ed99566d5167c35e96f9670028'),
            ('grconvnet_dir', '/home/rosuser/colcon_ws/models/grconvnet_rgb'),
            # shape_contours, graspcnn or grconvnet_<grasp_anything|jacquard|cornell>
            ('grasp_model', 'shape_contours'),
            ('shape_image_size', 128),
            ('shape_max_opening', 0.045),
            ('shape_contour_epsilon', 0.02),
            # white (255) in the shape image is the top of the object, black (0) this far [m]
            # below it and lower
            ('shape_height_range', 0.03),
            # shape-image pixels below this value are ignored for the contour;
            # 128 is 1.5 cm below the top
            ('shape_pixel_threshold', 128),
            # 3x3 morphological closings of the contour mask; closes 1-2 px
            # gaps from sparse clouds on small objects (0 disables)
            ('shape_close_iterations', 2),
            # score points per millimetre from the shape's mass centre
            ('shape_center_weight', 2.0),
            # score points per degree of summed revolute-joint movement to a candidate
            ('shape_joint_weight', 0.25),
            ('grasp_crop_margin', 0.2),
            ('grasp_fit_opening', True),
            ('device', 'cuda'),
        ])
        self.p = lambda name: self.get_parameter(name).value  # noqa: E731

        self._bridge = CvBridge()
        self._cb = ReentrantCallbackGroup()
        self.kinect = _LatestCompressed()
        self.wrist = _LatestCompressed()
        self._camera_info = None
        self._wrist_info = None
        self._srdf_states = {}
        self._urdf_xml = None
        self._urdf_event = threading.Event()
        self._scara = None
        self._scara_loaded = False
        self._scara_lock = threading.Lock()
        self._joint_lock = threading.Condition()
        self._joint_positions = {}
        self._claw = (None, 0.0)  # (position, time.monotonic() of the joint state)
        self._kinect_tilt = (None, 0.0, None)  # like _claw, plus the stamp of the joint state

        self.create_subscription(CompressedImage, self.p('kinect_image_topic'), self.kinect.put,
                                 qos_profile_sensor_data, callback_group=self._cb)
        self.create_subscription(CompressedImage, self.p('wrist_image_topic'), self.wrist.put,
                                 qos_profile_sensor_data, callback_group=self._cb)
        self.create_subscription(CameraInfo, self.p('kinect_info_topic'), self._on_info,
                                 qos_profile_sensor_data, callback_group=self._cb)
        self.create_subscription(CameraInfo, self.p('wrist_info_topic'), self._on_wrist_info,
                                 qos_profile_sensor_data, callback_group=self._cb)
        self.create_subscription(JointState, '/joint_states', self._on_joint_states, 10,
                                 callback_group=self._cb)
        self.claw_pub = self.create_publisher(Float64MultiArray, self.p('claw_command_topic'), 1)
        self.kinect_pub = self.create_publisher(
            Float64MultiArray, self.p('kinect_command_topic'), 1)
        self.create_subscription(
            String, self.p('urdf_topic'), self._on_urdf,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            callback_group=self._cb)
        self.create_subscription(
            String, self.p('srdf_topic'), self._on_srdf,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            callback_group=self._cb)

        self.tf_buffer = Buffer()
        self._tf_listener = TransformListener(self.tf_buffer, self)

        self.preliminary_pub = self.create_publisher(PoseStamped, '~/preliminary_pose', 1)
        self.pre_grasp_pub = self.create_publisher(PoseStamped, '~/pre_grasp_pose', 1)
        self.pick_pub = self.create_publisher(PoseStamped, '~/pick_pose', 1)
        # Latched for viewers that start later. The first message removes the markers of a
        # previous run.
        self.table_pub = self.create_publisher(
            MarkerArray, '~/table_markers',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.dock_pub = self.create_publisher(PoseStamped, '~/dock_pose', 1)
        self.publish_table(None)
        self._navigate_client = ActionClient(self, NavigateToPose, self.p('navigate_action'),
                                             callback_group=self._cb)
        self._costmap_client = self.create_client(
            GetCostmap, self.p('costmap_service'), callback_group=self._cb)
        self._stereo_clients = [
            self.create_client(Empty, self.p(name), callback_group=self._cb)
            for name in ('stereo_first_service', 'stereo_second_service')]
        self._detect_client = self.create_client(
            DetectObject, self.p('detect_object_service'), callback_group=self._cb)
        self._correspondence_client = self.create_client(
            MatchCorrespondence, self.p('match_correspondence_service'), callback_group=self._cb)
        self._move_client = ActionClient(self, MoveGroup, self.p('move_group_action'),
                                         callback_group=self._cb)
        self._ik_client = self.create_client(GetPositionIK, self.p('compute_ik_service'),
                                             callback_group=self._cb)
        self._validity_client = self.create_client(
            GetStateValidity, self.p('state_validity_service'), callback_group=self._cb)
        self._move_group_params_client = self.create_client(
            GetParameters, f'{self.p("move_group_node").rstrip("/")}/get_parameters',
            callback_group=self._cb)

    # ---- inputs -------------------------------------------------------------------------

    def _on_info(self, msg):
        self._camera_info = msg

    def _on_wrist_info(self, msg):
        self._wrist_info = msg

    def _on_joint_states(self, msg):
        now = time.monotonic()
        with self._joint_lock:
            for name, pos in zip(msg.name, msg.position):
                self._joint_positions[name] = float(pos)
            self._joint_lock.notify_all()
        joint = self.p('claw_joint')
        if joint in msg.name:
            self._claw = (msg.position[msg.name.index(joint)], now)
        joint = self.p('kinect_joint')
        if joint in msg.name:
            self._kinect_tilt = (msg.position[msg.name.index(joint)], now, msg.header.stamp)

    def _on_urdf(self, msg):
        with self._scara_lock:
            self._urdf_xml = msg.data
            self._scara = None
            self._scara_loaded = False
        self._urdf_event.set()

    def _on_srdf(self, msg):
        try:
            self._srdf_states = parse_group_states(msg.data)
        except ET.ParseError as error:
            self.get_logger().error(f'Cannot parse SRDF: {error}')

    def camera_matrix(self):
        info = self._camera_info
        if info is None:
            raise RosError(f'No camera info on {self.p("kinect_info_topic")}')
        return np.array(info.k, dtype=np.float64).reshape(3, 3), (info.height, info.width)

    def wrist_camera_matrix(self):
        """Rectified intrinsics of the wrist camera (left 3x3 of P)."""
        info = self._wrist_info
        if info is None:
            raise RosError(f'No camera info on {self.p("wrist_info_topic")}')
        return np.array(info.p, dtype=np.float64).reshape(3, 4)[:, :3]

    def _call_stereo(self, index):
        client = self._stereo_clients[index]
        if not client.wait_for_service(timeout_sec=self.p('server_wait_timeout_s')):
            raise RosError(f'Stereo service {client.srv_name} not available '
                           '(is xyz_stereo stereo_cloud running?)')
        future = client.call_async(Empty.Request())
        self._wait(future, self.p('stereo_timeout_s'), f'calling {client.srv_name}')

    def trigger_stereo_first(self):
        self._call_stereo(0)

    def trigger_stereo_second(self):
        """Trigger the second stereo view and return the resulting cloud message."""
        received = threading.Event()
        holder = {}

        def on_cloud(msg):
            if not received.is_set():
                holder['msg'] = msg
                received.set()

        sub = self.create_subscription(PointCloud2, self.p('stereo_cloud_topic'), on_cloud,
                                       qos_profile_sensor_data, callback_group=self._cb)
        try:
            self._call_stereo(1)
            if not received.wait(self.p('stereo_timeout_s')):
                raise RosError(f'No stereo cloud on {self.p("stereo_cloud_topic")} '
                               '(see the stereo_cloud log)')
        finally:
            self.destroy_subscription(sub)
        return holder['msg']

    def grab_depth(self):
        """Subscribe to the depth topic until one image arrives; returns (depth, header)."""
        msg = self._grab(Image, self.p('kinect_depth_topic'))
        return self._bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough'), msg.header

    def grab_point_image(self):
        """New HxWx3 point image of the whole depth camera view in its own frame; returns
        (points, header)."""
        source = self.p('table_source')
        try:
            if source == 'cloud':
                msg = self._grab(PointCloud2, self.p('table_cloud_topic'))
                return cloud_msg_to_point_image(msg), msg.header
            if source == 'depth':
                info = self._grab(CameraInfo, self.p('table_info_topic'))
                if any(info.d):
                    raise RosError(f'{self.p("table_depth_topic")} has lens distortion, '
                                   'use table_source "cloud"')
                msg = self._grab(Image, self.p('table_depth_topic'))
                if (msg.width, msg.height) != (info.width, info.height):
                    raise RosError(f'{self.p("table_info_topic")} does not fit the depth image')
                depth = self._bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
                K = np.array(info.k, dtype=np.float64).reshape(3, 3)
                return depth_to_point_image(depth_to_meters(depth), K), msg.header
        except ValueError as error:
            raise RosError(str(error)) from error
        raise RosError(f'Unknown table_source "{source}", use "cloud" or "depth"')

    def _grab(self, message_type, topic, accept=lambda msg: True, timeout_s=None):
        """Subscribe to a topic until one accepted message arrives."""
        received = threading.Event()
        holder = {}

        def on_message(msg):
            if not received.is_set() and accept(msg):
                holder['msg'] = msg
                received.set()

        sub = self.create_subscription(message_type, topic, on_message,
                                       qos_profile_sensor_data, callback_group=self._cb)
        try:
            if not received.wait(timeout_s or self.p('depth_timeout_s')):
                raise RosError(f'No {message_type.__name__} on {topic}')
        finally:
            self.destroy_subscription(sub)
        return holder['msg']

    def lookup(self, target, source, stamp=None):
        """Return (R, t) of source in target, at stamp if available, else the latest."""
        timeout = Duration(seconds=self.p('tf_timeout_s'))
        try:
            tf = self.tf_buffer.lookup_transform(
                target, source, Time.from_msg(stamp) if stamp else Time(), timeout=timeout)
        except TransformException:
            if stamp is None:
                raise
            try:
                tf = self.tf_buffer.lookup_transform(target, source, Time(), timeout=timeout)
            except TransformException as error:
                raise RosError(f'No transform {target} -> {source}: {error}')
        t, q = tf.transform.translation, tf.transform.rotation
        return quaternion_to_matrix(q.x, q.y, q.z, q.w), np.array([t.x, t.y, t.z])

    def base_in_map(self, stamp=None):
        """(R, t) of the base frame in the map at exactly this time, by default now."""
        return self._lookup_exact(self.p('map_frame'), self.p('base_frame'), stamp)

    def robot_pose(self, frame):
        """(x, y, yaw) of robot_frame now."""
        rotation, translation = self._lookup_exact(frame, self.p('robot_frame'))
        return (float(translation[0]), float(translation[1]),
                math.atan2(rotation[1, 0], rotation[0, 0]))

    def tool_position(self):
        """xyz of the tool in the base frame now."""
        return self._lookup_exact(self.p('base_frame'), self.p('tool_frame'))[1]

    def _lookup_exact(self, target, source, stamp=None):
        """Like lookup, but never falls back to another time; None = now."""
        stamp = Time.from_msg(stamp) if stamp else self.get_clock().now()
        try:
            tf = self.tf_buffer.lookup_transform(
                target, source, stamp, timeout=Duration(seconds=self.p('tf_timeout_s')))
        except TransformException as error:
            raise RosError(f'No transform {target} -> {source}: {error}') from error
        t, q = tf.transform.translation, tf.transform.rotation
        return quaternion_to_matrix(q.x, q.y, q.z, q.w), np.array([t.x, t.y, t.z])

    def footprint(self):
        return np.array(json.loads(self.p('footprint')), dtype=np.float64)

    def grab_costmap(self):
        """The global costmap of Nav2 (map and current obstacles), updated after this call.

        From the service, because the latched topic holds an old map without its updates.
        """
        timeout = self.p('costmap_timeout_s')
        if not self._costmap_client.wait_for_service(timeout_sec=timeout):
            raise RosError(f'No costmap: {self.p("costmap_service")} is not available. '
                           'Is the navigation running?')
        now = self.get_clock().now()
        try:
            self._grab(PolygonStamped, self.p('costmap_footprint_topic'),
                       lambda msg: Time.from_msg(msg.header.stamp) >= now, timeout)
        except RosError as error:
            raise RosError(f'The costmap is outdated, it had no update for {timeout:.0f} s. '
                           'Is the navigation active?') from error
        future = self._costmap_client.call_async(GetCostmap.Request())
        self._wait(future, timeout, 'reading the costmap')
        costmap = future.result().map
        if costmap.header.frame_id != self.p('map_frame'):
            raise RosError(f'The costmap is in the frame "{costmap.header.frame_id}" instead of '
                           f'"{self.p("map_frame")}"')
        info = costmap.metadata
        return Costmap(np.asarray(costmap.data, dtype=np.uint8).reshape(info.size_y, info.size_x),
                       info.resolution, (info.origin.position.x, info.origin.position.y))

    def capture_wrist(self, after):
        frame = self.wrist.wait_received_after(after, self.p('wrist_timeout_s'))
        if frame is None:
            raise RosError(f'No wrist image on {self.p("wrist_image_topic")}')
        return frame

    # ---- vision services ----------------------------------------------------------------

    def detect_object(self, image_rgb, prompt, stop=None):
        """Call the detection service and return a Segmentation."""
        check_stop(stop)
        if not self._detect_client.wait_for_service(timeout_sec=self.p('server_wait_timeout_s')):
            raise RosError(
                f'Detection service {self._detect_client.srv_name} not available '
                '(is object_grasping detection_node running?)')
        request = DetectObject.Request()
        request.image = rgb_to_image_msg(image_rgb)
        request.prompt = prompt
        check_stop(stop)
        future = self._detect_client.call_async(request)
        self._wait_for_vision(future, 'detect_timeout_s', self._detect_client, stop)
        response = future.result()
        if not response.success:
            raise RosError(response.error_message or 'Object detection service failed')
        h, w = image_rgb.shape[:2]
        if not response.found or not response.detections:
            return Segmentation(
                masks=np.zeros((0, h, w), dtype=bool),
                scores=np.zeros(0, dtype=np.float32),
                boxes=np.zeros((0, 4), dtype=np.float32),
            )
        masks = np.stack([image_msg_to_mask(det.mask) for det in response.detections], axis=0)
        scores = np.array([det.score for det in response.detections], dtype=np.float32)
        boxes = np.array(
            [[det.bbox.x_min, det.bbox.y_min, det.bbox.x_max, det.bbox.y_max]
             for det in response.detections],
            dtype=np.float32,
        )
        return Segmentation(masks=masks, scores=scores, boxes=boxes)

    def match_correspondence(self, source_rgb, source_mask, target_rgb, stop=None):
        """Call the correspondence service and return a Correspondence."""
        check_stop(stop)
        if not self._correspondence_client.wait_for_service(
                timeout_sec=self.p('server_wait_timeout_s')):
            raise RosError(
                f'Correspondence service {self._correspondence_client.srv_name} not available '
                '(is object_grasping correspondence_node running?)')
        request = MatchCorrespondence.Request()
        request.source_image = rgb_to_image_msg(source_rgb)
        request.source_mask = mask_to_image_msg(source_mask)
        request.target_image = rgb_to_image_msg(target_rgb)
        check_stop(stop)
        future = self._correspondence_client.call_async(request)
        self._wait_for_vision(future, 'correspondence_timeout_s', self._correspondence_client, stop)
        response = future.result()
        if not response.success:
            raise RosError(response.error_message or 'Correspondence service failed')
        target_mask = image_msg_to_mask(response.target_mask)
        return Correspondence(
            mask=target_mask,
            probability=None,
            visibility=float(response.visibility),
        )

    def _wait_for_vision(self, future, timeout_param, client, stop):
        try:
            self._wait(future, self.p(timeout_param), f'calling {client.srv_name}', stop=stop)
        except StopRequested:
            future.cancel()  # Stop waiting locally; a ROS service has no remote cancel.
            raise

    # ---- outputs ------------------------------------------------------------------------

    def tool_yaw(self):
        try:
            rotation, _ = self.lookup(self.p('base_frame'), self.p('tool_frame'))
        except TransformException as error:
            raise RosError(f'No transform to {self.p("tool_frame")}: {error}')
        return math.atan2(rotation[1, 0], rotation[0, 0])

    def _pose(self, xyz, quaternion):
        pose = PoseStamped()
        pose.header.frame_id = self.p('base_frame')
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, xyz)
        (pose.pose.orientation.x, pose.pose.orientation.y,
         pose.pose.orientation.z, pose.pose.orientation.w) = quaternion
        return pose

    def publish_targets(self, preliminary, pre_grasp, yaw):
        self.preliminary_pub.publish(self._pose(preliminary, (0.0, 0.0, 0.0, 1.0)))
        self.pre_grasp_pub.publish(self.tool_pose(pre_grasp, yaw))

    def publish_pick(self, position, yaw):
        self.pick_pub.publish(self.tool_pose(position, yaw))

    def publish_table(self, table, dock=None):
        """Show the table edges: free ones green, others red, the closest free one thick; and
        the robot outline at the edge: blue docked, orange with a gap. The table is in the base
        frame, with a dock pose both are in the map. None removes all."""
        markers = [Marker(action=Marker.DELETEALL)]
        for i, edge in enumerate(table.edges if table is not None else []):
            marker = Marker(ns='table_edges', id=i, type=Marker.CUBE, action=Marker.ADD)
            center, along = (edge.start + edge.end) / 2, edge.end - edge.start
            yaw = math.atan2(along[1], along[0])
            marker.pose = self._pose(
                center, (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))).pose
            marker.scale.x = edge.length
            marker.scale.y = marker.scale.z = 0.03 if edge is table.nearest_edge else 0.012
            marker.color.r, marker.color.g = (0.0, 1.0) if edge.kind == FREE else (1.0, 0.0)
            marker.color.a = 1.0
            markers.append(marker)
        for marker in markers:
            marker.header.frame_id = self.p('base_frame' if dock is None else 'map_frame')
        if dock is not None:
            for i, (start, end) in enumerate(dock.lines(self.footprint())):
                marker = Marker(ns='dock_pose', id=i, type=Marker.CUBE, action=Marker.ADD)
                marker.header.frame_id = self.p('map_frame')
                (x, y), along = (start + end) / 2, end - start
                yaw = math.atan2(along[1], along[0])
                marker.pose = self._pose(
                    (x, y, 0.01), (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))).pose
                marker.scale.x = float(np.linalg.norm(along))
                marker.scale.y = marker.scale.z = 0.02
                color = marker.color
                color.r, color.g, color.b = (0.0, 0.6, 1.0) if dock.docked else (1.0, 0.5, 0.0)
                color.a = 1.0
                markers.append(marker)
            pose = self._pose((dock.x, dock.y, 0.0),
                              (0.0, 0.0, math.sin(dock.yaw / 2.0), math.cos(dock.yaw / 2.0)))
            pose.header.frame_id = self.p('map_frame')
            self.dock_pub.publish(pose)
        for marker in markers:
            marker.header.stamp = self.get_clock().now().to_msg()
        self.table_pub.publish(MarkerArray(markers=markers))

    # ---- arm ----------------------------------------------------------------------------

    def claw_position(self):
        """Joint position [rad] of the claw now."""
        return self._fresh(self._claw, self.p('claw_joint'))

    def kinect_tilt(self):
        """Tilt [rad] of the Kinect now."""
        return self._fresh(self._kinect_tilt, self.p('kinect_joint'))

    @staticmethod
    def _fresh(state, joint, max_age=1.0):
        position, received = state[:2]
        if position is None or time.monotonic() - received > max_age:
            raise RosError(f'No current {joint} position on /joint_states')
        return position

    def elbow_position(self, wait_timeout=1.0):
        """Current position of elbow_joint from /joint_states, waiting briefly if needed."""
        elbow = self.p('elbow_joint')
        deadline = time.monotonic() + wait_timeout
        with self._joint_lock:
            while elbow not in self._joint_positions:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._joint_lock.wait(remaining)
            return self._joint_positions[elbow]

    def current_arm_joints(self, wait_timeout=1.0):
        """Current {joint: position} of the arm joints from /joint_states, or None."""
        joints = list(self.p('arm_joints'))
        deadline = time.monotonic() + wait_timeout
        with self._joint_lock:
            while any(name not in self._joint_positions for name in joints):
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._joint_lock.wait(remaining)
            return {name: self._joint_positions[name] for name in joints}

    def elbow_sign(self, wait_timeout=1.0):
        """Current SCARA elbow branch (+1 for elbow >= 0, -1 for elbow < 0)."""
        pos = self.elbow_position(wait_timeout=wait_timeout)
        if pos is None:
            self.get_logger().warning(
                f'No {self.p("elbow_joint")} state on /joint_states; assuming positive elbow')
            return 1
        return elbow_sign_of(pos)

    def _load_moveit_joint_limits(self):
        """Query MoveIt joint_limits.yaml position overrides from move_group, if available."""
        if not self._move_group_params_client.wait_for_service(timeout_sec=1.0):
            return {}
        overrides = {}
        # Query per joint: rclcpp's get_parameters returns [] if any requested name is undeclared.
        for joint in self.p('arm_joints'):
            prefix = f'robot_description_planning.joint_limits.{joint}'
            names = [
                f'{prefix}.has_position_limits',
                f'{prefix}.min_position',
                f'{prefix}.max_position',
            ]
            future = self._move_group_params_client.call_async(GetParameters.Request(names=names))
            try:
                self._wait(future, 2.0, f'reading MoveIt joint limits for {joint}')
            except RosError as error:
                self.get_logger().warning(f'Could not read MoveIt joint limits: {error}')
                continue
            values = future.result().values
            if len(values) != 3:
                continue
            has_lim, min_val, max_val = values
            has_bounds = (
                has_lim.type == ParameterType.PARAMETER_BOOL,
                has_lim.bool_value,
                min_val.type == ParameterType.PARAMETER_DOUBLE,
                max_val.type == ParameterType.PARAMETER_DOUBLE,
            )
            if all(has_bounds):
                overrides[joint] = (min_val.double_value, max_val.double_value)
        return overrides

    def _get_scara(self):
        """Lazily parse ScaraKinematics from /robot_description + MoveIt joint limits."""
        with self._scara_lock:
            if self._scara_loaded:
                return self._scara
        if not self._urdf_event.wait(timeout=1.0):
            return None
        with self._scara_lock:
            if self._scara_loaded:
                return self._scara
            urdf_xml = self._urdf_xml
        if not urdf_xml:
            return None
        overrides = self._load_moveit_joint_limits()
        try:
            scara = ScaraKinematics.from_urdf(
                urdf_xml,
                self.p('base_frame'),
                self.p('tool_frame'),
                self.p('arm_joints'),
                limit_overrides=overrides,
            )
        except (ET.ParseError, ValueError) as error:
            self.get_logger().warning(
                f'Analytical SCARA IK disabled ({error}); falling back to MoveIt /compute_ik')
            scara = None
        else:
            self.get_logger().info(
                f'Loaded analytical SCARA IK ({scara.joint_names}); limits={scara.limits}')
        with self._scara_lock:
            self._scara = scara
            self._scara_loaded = True
            return self._scara

    def check_state_validity(self, joints):
        """Return True if the arm joint configuration is collision-free in MoveIt."""
        if not self._validity_client.wait_for_service(
                timeout_sec=self.p('server_wait_timeout_s')):
            raise RosError(
                f'State validity service {self.p("state_validity_service")} not available')
        request = GetStateValidity.Request()
        request.group_name = self.p('planning_group')
        request.robot_state.is_diff = True
        request.robot_state.joint_state.name = list(joints.keys())
        request.robot_state.joint_state.position = [float(v) for v in joints.values()]
        future = self._validity_client.call_async(request)
        self._wait(future, self.p('server_wait_timeout_s'), 'checking state validity')
        return bool(future.result().valid)

    def _joint_constraints(self, joints):
        constraints = Constraints()
        tol = self.p('joint_goal_tolerance')
        for joint_name, position in joints.items():
            joint = JointConstraint()
            joint.joint_name = joint_name
            joint.position = float(position)
            joint.tolerance_above = joint.tolerance_below = tol
            joint.weight = 1.0
            constraints.joint_constraints.append(joint)
        return constraints

    def _elbow_sign_constraint(self, elbow_sign, current_elbow=None, margin=0.02):
        """JointConstraint locking elbow_joint to one side of 0 (positive or negative branch)."""
        scara = self._get_scara()
        lower, upper = scara.elbow_limits if scara is not None else (-math.pi, math.pi)
        if elbow_sign > 0:
            lo = 0.0
            if current_elbow is not None and -0.05 <= current_elbow < 0.0:
                lo = current_elbow - margin
            hi = upper + margin
        else:
            lo = lower - margin
            hi = 0.0
            if current_elbow is not None and 0.0 < current_elbow <= 0.05:
                hi = current_elbow + margin
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        joint = JointConstraint()
        joint.joint_name = self.p('elbow_joint')
        joint.position = float(mid)
        joint.tolerance_below = float(half)
        joint.tolerance_above = float(half)
        joint.weight = 1.0
        constraints = Constraints()
        constraints.joint_constraints.append(joint)
        return constraints

    def _pose_in_base(self, pose_stamped):
        """Return (xyz, rotation_3x3) of pose_stamped in base_frame."""
        pos = pose_stamped.pose.position
        ori = pose_stamped.pose.orientation
        xyz = np.array([pos.x, pos.y, pos.z], dtype=np.float64)
        rot = quaternion_to_matrix(ori.x, ori.y, ori.z, ori.w)
        frame = pose_stamped.header.frame_id
        base_frame = self.p('base_frame')
        if frame and frame != base_frame:
            r_tf, t_tf = self.lookup(base_frame, frame)
            xyz = r_tf @ xyz + t_tf
            rot = r_tf @ rot
        return xyz, rot

    def _compute_ik_moveit(self, pose_stamped, elbow_sign=None):
        """Fallback MoveIt /compute_ik call, optionally constrained to one elbow sign."""
        if not self._ik_client.wait_for_service(timeout_sec=self.p('server_wait_timeout_s')):
            raise RosError(f'IK service {self.p("compute_ik_service")} not available')
        request = GetPositionIK.Request()
        request.ik_request.group_name = self.p('planning_group')
        request.ik_request.ik_link_name = self.p('tool_frame')
        request.ik_request.robot_state.is_diff = True
        request.ik_request.pose_stamped = pose_stamped
        request.ik_request.avoid_collisions = True
        if elbow_sign is not None:
            request.ik_request.robot_state.joint_state.name = [self.p('elbow_joint')]
            request.ik_request.robot_state.joint_state.position = [1.0 if elbow_sign > 0 else -1.0]
            request.ik_request.constraints = self._elbow_sign_constraint(elbow_sign)
        future = self._ik_client.call_async(request)
        self._wait(future, self.p('server_wait_timeout_s'), 'computing IK')
        response = future.result()
        error = response.error_code
        if error.val != MoveItErrorCodes.SUCCESS:
            detail = f': {error.message}' if error.message else ''
            raise IkError(f'IK failed (MoveIt error code {error.val}{detail})')
        arm_joints = set(self.p('arm_joints'))
        js = response.solution.joint_state
        joints = {name: pos for name, pos in zip(js.name, js.position) if name in arm_joints}
        missing = arm_joints - joints.keys()
        if missing:
            raise RosError(f'IK solution missing joints: {", ".join(sorted(missing))}')
        return joints

    def compute_ik_branches(self, pose_stamped):
        """Solve all valid, collision-free SCARA elbow branches for pose_stamped.

        Returns {elbow_sign: {joint_name: position}} with keys in {+1, -1}.
        """
        scara = self._get_scara()
        if scara is not None and self._validity_client.wait_for_service(timeout_sec=1.0):
            xyz, rot = self._pose_in_base(pose_stamped)
            candidates = scara.solve_all(xyz, rot)
            valid = {}
            checked_straight = None
            for sign, joints in candidates.items():
                if abs(joints[scara.elbow_joint]) <= 1e-6:
                    if checked_straight is None:
                        checked_straight = self.check_state_validity(joints)
                    is_valid = checked_straight
                else:
                    is_valid = self.check_state_validity(joints)
                if is_valid:
                    valid[sign] = joints
            return valid

        elbow = self.p('elbow_joint')
        valid = {}
        for sign in (1, -1):
            try:
                joints = self._compute_ik_moveit(pose_stamped, elbow_sign=sign)
            except IkError:
                continue
            q3 = joints[elbow]
            if abs(q3) <= 1e-6:
                valid[1] = joints
                valid[-1] = dict(joints)
            elif elbow_sign_of(q3) == sign:
                valid[sign] = joints
        return valid

    def slider_diagnosis(self, pose_stamped):
        """(required_slider, (min, max)) for a tool pose, or None if unavailable.

        Uses the analytical SCARA model: the required prismatic joint_slider
        value (unclamped) and its limits. None when no analytical model is
        loaded or the pose orientation is not achievable by the SCARA arm.
        """
        scara = self._get_scara()
        if scara is None:
            return None
        xyz, rot = self._pose_in_base(pose_stamped)
        required = scara.required_slider(xyz, rot)
        if required is None:
            return None
        return required, scara.slider_limits

    def compute_ik(self, pose_stamped, elbow_sign=None):
        """Solve IK for tool_frame at pose_stamped; return {joint_name: position} for arm.

        When elbow_sign is None, prefers the robot's current elbow configuration and falls
        back to the flipped branch only if the current branch cannot reach the pose.
        """
        branches = self.compute_ik_branches(pose_stamped)
        if elbow_sign is not None:
            if elbow_sign in branches:
                return branches[elbow_sign]
            side = 'positive' if elbow_sign > 0 else 'negative'
            raise IkError(f'No valid IK solution with {self.p("elbow_joint")} {side}')
        start_sign = self.elbow_sign()
        for sign in (start_sign, -start_sign):
            if sign in branches:
                return branches[sign]
        raise IkError('No valid IK solution (unreachable, joint limits, or collision)')

    def set_claw(self, position, tolerance=0.02, still_s=0.4, stop=None):
        """Command the claw and wait until it reaches position or stops moving (blocked by
        an object); returns the final claw position."""
        if self.claw_pub.get_subscription_count() == 0:
            raise RosError(f'Nobody listens on {self.p("claw_command_topic")}')
        start = time.monotonic()
        command = Float64MultiArray(data=[float(position)])
        if stop is None:
            self.claw_pub.publish(command)
        else:
            stop.dispatch(self.claw_pub.publish, command)
        deadline = start + self.p('claw_timeout_s')
        last, last_change = None, start
        try:
            while time.monotonic() < deadline:
                check_stop(stop)
                current, stamp = self._claw
                if current is not None and stamp > start:
                    if abs(current - position) <= tolerance:
                        return current
                    if last is None or abs(current - last) > 0.005:
                        last, last_change = current, time.monotonic()
                    elif time.monotonic() - last_change > still_s:
                        return current
                time.sleep(0.02)
            check_stop(stop)
        except StopRequested as error:
            current, stamp = self._claw
            fresh_state = current is not None and time.monotonic() - stamp <= 1.0
            if not fresh_state or not self.claw_pub.get_subscription_count():
                raise StopRequested(
                    'Claw stop unconfirmed: no fresh joint state or controller') from error
            try:
                self.claw_pub.publish(Float64MultiArray(data=[float(current)]))
            except Exception as hold_error:
                raise StopRequested(f'Claw stop unconfirmed: {hold_error}') from hold_error
            raise
        current, _ = self._claw
        if current is None:
            raise RosError(f'No {self.p("claw_joint")} position on /joint_states')
        return current

    def tilt_kinect(self, tilt, still_s=0.3, stop=None):
        """Tilt the Kinect to tilt [rad], wait until it has arrived and is still and an image
        taken afterwards is there, so that later detections cannot use an older one."""
        if self.kinect_pub.get_subscription_count() == 0:
            raise RosError(f'Nobody listens on {self.p("kinect_command_topic")}')
        joint = self.p('kinect_joint')
        start = time.monotonic()
        command = Float64MultiArray(data=[float(tilt)])
        if stop is None:
            self.kinect_pub.publish(command)
        else:
            stop.dispatch(self.kinect_pub.publish, command)
        deadline = start + self.p('tilt_timeout_s')
        last, last_change = None, start
        try:
            while True:
                check_stop(stop)
                current, received, stamp = self._kinect_tilt
                fresh = current is not None and received > start
                if fresh:
                    if last is None or abs(current - last) > 0.002:
                        last, last_change = current, received
                    elif (abs(current - tilt) <= self.p('tilt_tolerance')
                          and received - last_change >= still_s):
                        break
                if time.monotonic() > deadline:
                    if not fresh:
                        raise RosError(f'No {joint} position on /joint_states')
                    raise RosError(f'The Kinect did not reach {math.degrees(tilt):.0f} deg, '
                                   f'{joint} is at {math.degrees(current):.0f} deg')
                time.sleep(0.02)
        except StopRequested as error:
            current, received, _ = self._kinect_tilt
            if current is None or time.monotonic() - received > 1.0:
                raise StopRequested(
                    'Kinect stop unconfirmed: no fresh joint state') from error
            self.kinect_pub.publish(Float64MultiArray(data=[float(current)]))
            raise
        if self.kinect.wait_taken_after(stamp, self.p('kinect_timeout_s')) is None:
            raise RosError(f'No image on {self.p("kinect_image_topic")} after tilting the Kinect')
        return current

    def check_arm_folded(self):
        """Raise unless the arm is folded into the footprint; the slider height is free."""
        name = self.p('reset_state')
        if name not in self._srdf_states:
            raise RosError(f'SRDF group state "{name}" unknown (is move_group running?)')
        current = self.current_arm_joints()
        if current is None:
            raise RosError('No arm positions on /joint_states')
        for joint, folded in self._srdf_states[name][1].items():
            if joint != self.p('slider_joint') and \
                    abs(current[joint] - folded) > self.p('folded_tolerance'):
                raise RosError(
                    f'The arm is not folded, {joint} is at {math.degrees(current[joint]):.0f} '
                    f'instead of {math.degrees(folded):.0f} deg. Press "Reset arm" first')

    def drive_to(self, x, y, yaw, behavior_tree='', stop=None):
        """Drive robot_frame to a pose in the map with Nav2 and wait until it stands still. A
        stop, an error or a timeout cancels the goal."""
        goal = NavigateToPose.Goal(behavior_tree=behavior_tree)
        goal.pose = self._pose((x, y, 0.0), (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)))
        goal.pose.header.frame_id = self.p('map_frame')
        check_stop(stop)
        server_timeout = self.p('server_wait_timeout_s')
        available = self._navigate_client.wait_for_server(timeout_sec=server_timeout)
        check_stop(stop)
        if not available:
            raise RosError(f'{self.p("navigate_action")} is not available. '
                           'Is the navigation running?')
        send_goal = self._navigate_client.send_goal_async
        send_future = send_goal(goal) if stop is None else stop.dispatch(send_goal, goal)
        # A stop before the goal response still needs the handle to cancel that specific goal.
        try:
            self._wait(send_future, server_timeout, 'sending the goal to the navigation')
        except RosError as error:
            send_future.add_done_callback(self._cancel_late_goal)
            detail = f'{error}; goal state unknown, will cancel if accepted'
            if stop is not None and stop.requested:
                raise StopRequested(f'Drive stop unconfirmed: {detail}') from error
            raise RosError(detail) from error
        handle = send_future.result()
        if not handle.accepted:
            check_stop(stop)
            raise RosError('The navigation rejected the goal')
        result_future = handle.get_result_async()
        try:
            self._wait(result_future, self.p('drive_timeout_s'), 'driving', stop=stop,
                       alive=self._navigate_client.server_is_ready)
        except (StopRequested, RosError) as reason:
            try:
                if not result_future.done():
                    handle.cancel_goal_async()
                    self._wait(result_future, server_timeout, 'waiting for the navigation to stop')
                self._wait_until_still()
            except Exception as error:
                raise type(reason)(f'{reason}. Drive stop unconfirmed: {error}') from error
            raise
        response = result_future.result()
        if response.status == GoalStatus.STATUS_CANCELED:
            raise RosError('The drive was canceled by another program')
        if response.status != GoalStatus.STATUS_SUCCEEDED:
            result = response.result
            raise RosError('The navigation failed: ' + (
                result.error_msg or (f'error code {result.error_code}' if result.error_code
                                     else 'it gave no reason')))
        self._wait_until_still()

    def _wait_until_still(self, still_s=0.3, timeout=3.0):
        """Wait until the robot does not move in odometry."""
        deadline = time.monotonic() + timeout
        last, since = None, 0.0
        while time.monotonic() < deadline:
            pose = self.robot_pose(self.p('odom_frame'))
            if last is None or math.dist(pose[:2], last[:2]) > 0.002 or \
                    abs(math.remainder(pose[2] - last[2], 2 * math.pi)) > 0.005:
                last, since = pose, time.monotonic()
            elif time.monotonic() - since >= still_s:
                return
            time.sleep(0.02)
        raise RosError('the robot is still moving')

    def move_reset(self, stop=None):
        name = self.p('reset_state')
        if name not in self._srdf_states:
            raise RosError(f'SRDF group state "{name}" unknown (is move_group running?)')
        group, joints = self._srdf_states[name]
        joints = dict(joints)
        joints[self.p('slider_joint')] = self.p('reset_slider')
        self._move(group, self._joint_constraints(joints),
                   f'{name} (slider {self.p("reset_slider"):.3f})', stop=stop)

    def tool_pose(self, xyz, yaw):
        """PoseStamped of the tool at xyz with z down, rotated by yaw."""
        return self._pose(xyz, tool_down_quaternion(yaw))

    def move_joints(self, joints, what, elbow_sign=None, stop=None):
        """Move the arm to a precomputed joint target, optionally keeping elbow_joint sign."""
        check_stop(stop)
        path_constraints = None
        if elbow_sign is not None:
            path_constraints = self._elbow_sign_constraint(
                elbow_sign, current_elbow=self.elbow_position(wait_timeout=0.2))
        self._move(self.p('planning_group'), self._joint_constraints(joints), what,
                   path_constraints=path_constraints, stop=stop)

    def move_tool_to(self, xyz, yaw, elbow_sign=None):
        """Solve direct IK for tool_frame at (xyz, yaw) with z down and move the arm there."""
        link = self.p('tool_frame')
        joints = self.compute_ik(self.tool_pose(xyz, yaw), elbow_sign=elbow_sign)
        self.move_joints(
            joints,
            f'{link} at ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f})',
            elbow_sign=elbow_sign,
        )

    def _move(self, group, constraints, what, path_constraints=None, stop=None):
        goal = MoveGroup.Goal()
        goal.request.group_name = group
        goal.request.start_state.is_diff = True
        goal.request.goal_constraints.append(constraints)
        if path_constraints is not None:
            goal.request.path_constraints = path_constraints
        goal.request.num_planning_attempts = self.p('planning_attempts')
        goal.request.allowed_planning_time = self.p('planning_time_s')
        goal.request.max_velocity_scaling_factor = self.p('max_velocity_scaling')
        goal.request.max_acceleration_scaling_factor = self.p('max_acceleration_scaling')
        goal.planning_options.plan_only = False
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True

        check_stop(stop)
        server_timeout = self.p('server_wait_timeout_s')
        available = self._move_client.wait_for_server(timeout_sec=server_timeout)
        check_stop(stop)
        if not available:
            raise RosError(f'MoveIt action {self.p("move_group_action")} not available')
        send_goal = self._move_client.send_goal_async
        send_future = send_goal(goal) if stop is None else stop.dispatch(send_goal, goal)
        # A stop before the goal response still needs the handle to cancel that specific goal.
        try:
            self._wait(send_future, server_timeout, f'sending the goal for {what}')
        except RosError as error:
            send_future.add_done_callback(self._cancel_late_goal)
            detail = f'{error}; goal state unknown, will cancel if accepted'
            if stop is not None and stop.requested:
                raise StopRequested(f'Arm stop unconfirmed: {detail}') from error
            raise RosError(detail) from error
        handle = send_future.result()
        if not handle.accepted:
            check_stop(stop)
            raise RosError(f'MoveIt rejected the goal for {what}')
        result_future = handle.get_result_async()
        try:
            self._wait(result_future, self.p('execution_timeout_s'), f'moving to {what}',
                       stop=stop)
        except StopRequested:
            try:
                if not result_future.done():
                    handle.cancel_goal_async()
                    self._wait(result_future, server_timeout, 'waiting for MoveIt to stop')
                status = result_future.result().status
                if status not in (GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_ABORTED,
                                  GoalStatus.STATUS_SUCCEEDED):
                    raise RosError(f'MoveIt returned non-terminal goal status {status}')
            except Exception as error:
                raise StopRequested(f'Arm stop unconfirmed: {error}') from error
            raise
        except RosError:
            handle.cancel_goal_async()
            raise
        error = result_future.result().result.error_code
        if error.val != MoveItErrorCodes.SUCCESS:
            detail = f': {error.message}' if error.message else ''
            raise RosError(f'Moving to {what} failed (MoveIt error code {error.val}{detail})')
        self.get_logger().info(f'Reached {what}')

    def _cancel_late_goal(self, future):
        try:
            handle = future.result()
            if handle is not None and handle.accepted:
                handle.cancel_goal_async()
        except Exception as error:
            self.get_logger().error(f'Could not cancel a late goal: {error}')

    @staticmethod
    def _wait(future, timeout, what, stop=None, alive=lambda: True, lost_timeout=10.0):
        """alive: whether the action server is there; a result can be lost without it."""
        deadline = time.monotonic() + timeout
        last_seen = time.monotonic()
        while not future.done():
            check_stop(stop)
            if alive():
                last_seen = time.monotonic()
            elif time.monotonic() - last_seen > lost_timeout:
                raise RosError(f'Lost the action server while {what}')
            if time.monotonic() > deadline:
                raise RosError(f'Timed out {what}')
            time.sleep(0.01)
        check_stop(stop)
