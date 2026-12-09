"""ROS side of the object grasping UI: cameras, depth, TF, pose output and MoveIt arm moves.

All blocking methods (grab_depth, lookup, move_*, capture_wrist) are meant to be called from a
worker thread while the node is spun by an executor in another thread.
"""

import math
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import cv2
import numpy as np
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes
from moveit_msgs.srv import GetPositionIK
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

from object_grasping.geometry import quaternion_to_matrix


class RosError(Exception):
    pass


class IkError(RosError):
    pass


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
        deadline = time.monotonic() + timeout
        with self._lock:
            while self._msg is None or self._received < t:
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
            # must be rectified: grasp pixels are turned into rays with the info's P matrix
            ('wrist_image_topic', '/wrist_cam/image_rect/compressed'),
            ('wrist_info_topic', '/wrist_cam/camera_info'),
            ('stereo_first_service', '/trigger_first'),
            ('stereo_second_service', '/trigger_second'),
            ('stereo_cloud_topic', '/stereo/points'),
            # first stereo view: pre-grasp shifted along the tool y axis
            ('stereo_offset', 0.03),
            ('stereo_timeout_s', 3.0),
            # pause between reaching a stereo view and calling its trigger service
            ('stereo_settle_s', 1.0),
            ('pick_radius', 0.02),
            ('claw_command_topic', '/claw_forward_position_controller/commands'),
            ('claw_joint', 'joint_claw_active'),
            ('claw_open', 0.4),
            ('claw_closed', 0.0),
            ('claw_timeout_s', 3.0),
            # tool heights relative to the pick pose: approach/retreat above, grasp below
            ('pick_approach', 0.03),
            ('pick_depth', 0.01),
            ('base_frame', 'base_link'),
            ('tool_frame', 'tool0'),
            ('move_group_action', '/move_action'),
            ('compute_ik_service', '/compute_ik'),
            ('srdf_topic', '/robot_description_semantic'),
            ('planning_group', 'arm'),
            ('arm_joints', ['joint_slider', 'joint_2', 'joint_3', 'joint_4']),
            ('reset_state', 'door_grasp_folded'),
            ('reset_slider', 0.86),
            ('slider_joint', 'joint_slider'),
            ('joint_goal_tolerance', 0.005),
            # tool0 +x pointing along base_link -y (to the right of the robot), +z down
            ('pregrasp_yaw', -math.pi / 2.0),
            ('planning_time_s', 5.0),
            ('planning_attempts', 5),
            ('max_velocity_scaling', 0.5),
            ('max_acceleration_scaling', 0.5),
            ('execution_timeout_s', 60.0),
            ('server_wait_timeout_s', 5.0),
            ('tf_timeout_s', 1.0),
            ('depth_timeout_s', 3.0),
            ('wrist_timeout_s', 3.0),
            ('z_percentile', 95.0),
            ('pregrasp_offset', 0.10),
            ('sam3_model', 'vil-uob/sam3-litetext-s0'),
            ('sam3_threshold', 0.4),
            ('ccmp_path', '/home/rosuser/colcon_ws/models/ccmp'),
            ('ccmp_ttt_iters', 0),
            ('grasp_cnn_repo', 'Zainulabedin1/cornell-grasp-detection'),
            ('grasp_cnn_revision', '2244a04871ea83ed99566d5167c35e96f9670028'),
            ('grconvnet_dir', '/home/rosuser/colcon_ws/models/grconvnet_rgb'),
            # graspcnn or grconvnet_<grasp_anything|jacquard|cornell>
            ('grasp_model', 'grconvnet_cornell'),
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
        self._claw = (None, 0.0)  # (position, time.monotonic() of the joint state)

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
        self.create_subscription(
            String, self.p('srdf_topic'), self._on_srdf,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            callback_group=self._cb)

        self.tf_buffer = Buffer()
        self._tf_listener = TransformListener(self.tf_buffer, self)

        self.preliminary_pub = self.create_publisher(PoseStamped, '~/preliminary_pose', 1)
        self.pre_grasp_pub = self.create_publisher(PoseStamped, '~/pre_grasp_pose', 1)
        self.pick_pub = self.create_publisher(PoseStamped, '~/pick_pose', 1)
        self._stereo_clients = [
            self.create_client(Empty, self.p(name), callback_group=self._cb)
            for name in ('stereo_first_service', 'stereo_second_service')]
        self._move_client = ActionClient(self, MoveGroup, self.p('move_group_action'),
                                         callback_group=self._cb)
        self._ik_client = self.create_client(GetPositionIK, self.p('compute_ik_service'),
                                             callback_group=self._cb)

    # ---- inputs -------------------------------------------------------------------------

    def _on_info(self, msg):
        self._camera_info = msg

    def _on_wrist_info(self, msg):
        self._wrist_info = msg

    def _on_joint_states(self, msg):
        joint = self.p('claw_joint')
        if joint in msg.name:
            self._claw = (msg.position[msg.name.index(joint)], time.monotonic())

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
        received = threading.Event()
        holder = {}

        def on_depth(msg):
            if not received.is_set():
                holder['msg'] = msg
                received.set()

        sub = self.create_subscription(Image, self.p('kinect_depth_topic'), on_depth,
                                       qos_profile_sensor_data, callback_group=self._cb)
        try:
            if not received.wait(self.p('depth_timeout_s')):
                raise RosError(f'No depth image on {self.p("kinect_depth_topic")}')
        finally:
            self.destroy_subscription(sub)
        msg = holder['msg']
        return self._bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough'), msg.header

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

    def capture_wrist(self, after):
        frame = self.wrist.wait_received_after(after, self.p('wrist_timeout_s'))
        if frame is None:
            raise RosError(f'No wrist image on {self.p("wrist_image_topic")}')
        return frame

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

    # ---- arm ----------------------------------------------------------------------------

    def _joint_constraints(self, joints):
        constraints = Constraints()
        tol = self.p('joint_goal_tolerance')
        for joint_name, position in joints.items():
            joint = JointConstraint()
            joint.joint_name = joint_name
            joint.position = position
            joint.tolerance_above = joint.tolerance_below = tol
            joint.weight = 1.0
            constraints.joint_constraints.append(joint)
        return constraints

    def compute_ik(self, pose_stamped):
        """Solve IK for tool_frame at pose_stamped; return {joint_name: position} for arm."""
        if not self._ik_client.wait_for_service(timeout_sec=self.p('server_wait_timeout_s')):
            raise RosError(f'IK service {self.p("compute_ik_service")} not available')
        request = GetPositionIK.Request()
        request.ik_request.group_name = self.p('planning_group')
        request.ik_request.ik_link_name = self.p('tool_frame')
        request.ik_request.robot_state.is_diff = True
        request.ik_request.pose_stamped = pose_stamped
        request.ik_request.avoid_collisions = True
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

    def set_claw(self, position, tolerance=0.02, still_s=0.4):
        """Command the claw and wait until it reaches position or stops moving (blocked by
        an object); returns the final claw position."""
        if self.claw_pub.get_subscription_count() == 0:
            raise RosError(f'Nobody listens on {self.p("claw_command_topic")}')
        start = time.monotonic()
        self.claw_pub.publish(Float64MultiArray(data=[float(position)]))
        deadline = start + self.p('claw_timeout_s')
        last, last_change = None, start
        while time.monotonic() < deadline:
            current, stamp = self._claw
            if current is not None and stamp > start:
                if abs(current - position) <= tolerance:
                    return current
                if last is None or abs(current - last) > 0.005:
                    last, last_change = current, time.monotonic()
                elif time.monotonic() - last_change > still_s:
                    return current
            time.sleep(0.02)
        current, _ = self._claw
        if current is None:
            raise RosError(f'No {self.p("claw_joint")} position on /joint_states')
        return current

    def move_reset(self):
        name = self.p('reset_state')
        if name not in self._srdf_states:
            raise RosError(f'SRDF group state "{name}" unknown (is move_group running?)')
        group, joints = self._srdf_states[name]
        joints = dict(joints)
        joints[self.p('slider_joint')] = self.p('reset_slider')
        self._move(group, self._joint_constraints(joints),
                   f'{name} (slider {self.p("reset_slider"):.3f})')

    def tool_pose(self, xyz, yaw):
        """PoseStamped of the tool at xyz with z down, rotated by yaw."""
        return self._pose(xyz, tool_down_quaternion(yaw))

    def move_tool_to(self, xyz, yaw):
        """Solve direct IK for tool_frame at (xyz, yaw) with z down and move the arm there."""
        link = self.p('tool_frame')
        joints = self.compute_ik(self.tool_pose(xyz, yaw))
        self._move(self.p('planning_group'), self._joint_constraints(joints),
                   f'{link} at ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f})')

    def _move(self, group, constraints, what):
        goal = MoveGroup.Goal()
        goal.request.group_name = group
        goal.request.start_state.is_diff = True
        goal.request.goal_constraints.append(constraints)
        goal.request.num_planning_attempts = self.p('planning_attempts')
        goal.request.allowed_planning_time = self.p('planning_time_s')
        goal.request.max_velocity_scaling_factor = self.p('max_velocity_scaling')
        goal.request.max_acceleration_scaling_factor = self.p('max_acceleration_scaling')
        goal.planning_options.plan_only = False
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True

        if not self._move_client.wait_for_server(timeout_sec=self.p('server_wait_timeout_s')):
            raise RosError(f'MoveIt action {self.p("move_group_action")} not available')
        send_future = self._move_client.send_goal_async(goal)
        self._wait(send_future, self.p('server_wait_timeout_s'), f'sending the goal for {what}')
        handle = send_future.result()
        if not handle.accepted:
            raise RosError(f'MoveIt rejected the goal for {what}')
        result_future = handle.get_result_async()
        try:
            self._wait(result_future, self.p('execution_timeout_s'), f'moving to {what}')
        except RosError:
            handle.cancel_goal_async()
            raise
        error = result_future.result().result.error_code
        if error.val != MoveItErrorCodes.SUCCESS:
            detail = f': {error.message}' if error.message else ''
            raise RosError(f'Moving to {what} failed (MoveIt error code {error.val}{detail})')
        self.get_logger().info(f'Reached {what}')

    @staticmethod
    def _wait(future, timeout, what):
        deadline = time.monotonic() + timeout
        while not future.done():
            if time.monotonic() > deadline:
                raise RosError(f'Timed out {what}')
            time.sleep(0.01)
