"""Detection -> pre-grasp -> wrist correspondence steps, independent of the UI toolkit.

Every method may block (model inference, arm motion) and must run in a worker thread.
"""

import os
import time
from dataclasses import dataclass

import cv2
import numpy as np

from sensor_msgs_py.point_cloud2 import read_points_numpy

from object_grasping.geometry import (
    compute_grasp_targets, compute_pick_pose, compute_shape_pick_pose, depth_to_meters,
    mask_to_points, object_window, points_in_mask, transform_points)
from object_grasping.ros_interface import RosError, check_stop, tool_down_offset
from object_grasping.scara_ik import select_common_branch, select_stereo_plan
from object_grasping.table import TableError, choose_dock_pose, find_table

MAX_TOOL_ERROR = 0.01  # [m] at the first stereo pose


@dataclass
class Detection:
    image: np.ndarray  # frozen full Kinect RGB image
    crop: tuple  # (x, y, w, h) in the full image
    masks: np.ndarray  # NxHxW bool in crop coordinates
    scores: np.ndarray
    boxes: np.ndarray  # Nx4 (x0, y0, x1, y1) in crop coordinates
    depth_m: np.ndarray  # full image depth [m], registered to image
    K: np.ndarray
    camera_frame: str
    stamp: object
    selected: int = 0
    targets: object = None
    yaw: float = 0.0
    points: np.ndarray = None  # Nx3 points of the selected object in the base frame
    camera_pose: tuple = None  # (R, t) of camera_frame in the base frame
    offset: np.ndarray = None  # Detect again: from the stored position to the object, base frame

    @property
    def crop_image(self):
        x, y, w, h = self.crop
        return self.image[y:y + h, x:x + w]

    @property
    def mask(self):
        return self.masks[self.selected]


@dataclass
class WristView:
    image: np.ndarray  # rectified wrist image at the pre-grasp pose
    correspondence: object
    cloud: np.ndarray  # Nx3 stereo cloud in the base frame
    camera_pose: tuple  # (R, t) of the wrist camera in the base frame
    K: np.ndarray  # rectified wrist camera intrinsics
    tool_pose: tuple = None  # (R, t) of tool0 in the base frame at capture
    points_object_base: np.ndarray = None  # mask-filtered cloud points in the base frame
    points_tool: np.ndarray = None  # the same points in the tool0 frame


@dataclass
class FirstStereoPose:
    plan: object  # scara_ik.StereoPlan
    error: float  # [m] of the tool from plan.first_xyz, measured with TF
    height: float  # [m] of the tool above the object
    note: str = ''  # e.g. pre-grasp lowered because of the slider height limit


@dataclass
class GraspResult:
    image: np.ndarray
    correspondence: object
    grasp: object = None
    pick: object = None
    pick_error: str = ''
    shape_result: object = None
    pregrasp_note: str = ''  # e.g. pre-grasp lowered because of the slider height limit


class GraspPipeline:
    def __init__(self, node):
        self.node = node
        self.grasp_detectors = {}
        self.grasp_model = node.p('grasp_model')
        try:
            self.shape_contour_epsilon = float(node.p('shape_contour_epsilon'))
        except Exception:
            self.shape_contour_epsilon = 0.02
        try:
            self.shape_pixel_threshold = int(node.p('shape_pixel_threshold'))
        except Exception:
            self.shape_pixel_threshold = 128
        try:
            self.shape_joint_weight = float(node.p('shape_joint_weight'))
        except Exception:
            self.shape_joint_weight = 0.25
        self.shape_center_weight = self._shape_param('shape_center_weight', 1.0)
        self.detection = None
        self.prompt = ''  # of the last Detect, for Detect again
        self.table = None  # table.Table the detected object stands on, in the base frame
        self.map_table = None  # the same in the map, valid while the robot drives
        self.map_pose = None  # (R, t) of the base frame in the map when the table (after the
        # drive: the object) was seen
        self.map_error = ''  # why the two are missing
        self.dock = None  # table.DockPose in the map
        self.arrived = False  # the robot stands at the dock pose
        self.wrist = None  # WristView of the last pre-grasp move
        self.pick_pose = None
        self.pregrasp_height_lowered = False
        self.pregrasp_note = ''
        self.above_pick_height_lowered = False
        self.above_pick_note = ''

    def load_models(self, progress=lambda text: None):
        if self.grasp_model == 'shape_contours':
            progress('Shape contour grasp detection ready (no model to load)')
            return
        self._grasp_detector(progress)

    def _grasp_detector(self, progress):
        """The detector of the currently selected grasp model, loaded on first use."""
        from object_grasping.grasp_detection import (
            GRASP_MODELS, GraspCnnDetector, GrConvNetDetector)
        name = self.grasp_model
        if name not in GRASP_MODELS:
            raise RosError(f'Unknown grasp model "{name}", use one of {list(GRASP_MODELS)}')
        if name not in self.grasp_detectors:
            progress(f'Loading {GRASP_MODELS[name]} ...')
            p = self.node.p
            if name == 'graspcnn':
                detector = GraspCnnDetector(
                    p('grasp_cnn_repo'), p('grasp_cnn_revision'), device=p('device'))
            else:
                detector = GrConvNetDetector(
                    os.path.join(p('grconvnet_dir'), 'model_' + name.removeprefix('grconvnet_')),
                    device=p('device'))
            self.grasp_detectors[name] = detector
        return self.grasp_detectors[name]

    def _shape_param(self, name, default):
        try:
            return type(default)(self.node.p(name))
        except Exception:
            return default

    def _apply_joint_scoring(self, shape_result):
        """Add the joint-movement score component to every shape candidate in place.

        For each candidate the pick pose is solved with IK; the cheapest valid
        elbow branch (by summed revolute-joint movement in degrees from the
        current arm position) costs shape_joint_weight points per degree.
        Candidates without an IK solution get an infinite joint cost. If the
        node cannot report current joints / IK, scoring is left unchanged.
        """
        node = self.node
        get_current = getattr(node, 'current_arm_joints', None)
        tool_pose = getattr(node, 'tool_pose', None)
        branches_fn = getattr(node, 'compute_ik_branches', None)
        ik_fn = getattr(node, 'compute_ik', None)
        if get_current is None or tool_pose is None or (branches_fn is None and ik_fn is None):
            return
        try:
            current = get_current()
        except Exception:
            return
        if not current or self.wrist is None or self.wrist.tool_pose is None:
            return
        from object_grasping.shape_grasp import joint_movement_cost
        weight = float(getattr(self, 'shape_joint_weight', 0.25))
        reference_yaw = self.detection.yaw if self.detection is not None else 0.0
        for candidate in shape_result.candidates:
            try:
                pick = compute_shape_pick_pose(
                    self.wrist.points_object_base, self.wrist.points_tool,
                    *self.wrist.tool_pose, candidate.center_tool, candidate.angle_tool,
                    reference_yaw,
                    radius=self._shape_param('pick_radius', 0.02),
                    z_percentile=self._shape_param('z_percentile', 95.0))
                pose = tool_pose(pick.position, pick.yaw)
                if branches_fn is not None:
                    options = list(branches_fn(pose).values())
                else:
                    options = [ik_fn(pose)]
                if not options:
                    raise ValueError('no IK solution')
                cost, degrees = min(
                    (joint_movement_cost(current, joints, weight) for joints in options),
                    key=lambda item: item[0])
            except Exception:
                cost, degrees = float('inf'), float('inf')
            candidate.score_parts['joint'] = float(cost)
            candidate.score_parts['joint_deg'] = float(degrees)
            candidate.score = float(candidate.score + cost)
        shape_result.candidates.sort(key=lambda c: (c.score, c.opening))
        shape_result.selected = shape_result.candidates[0] if shape_result.candidates else None

    def detect_shape_grasp(self, progress=lambda text: None):
        """Shape-image grasp detection on the mask-filtered cloud in tool0."""
        wrist = self.wrist
        if wrist is None:
            raise RosError('No wrist image matched yet')
        from object_grasping.shape_grasp import detect_shape_grasp
        result = GraspResult(wrist.image, wrist.correspondence)
        self.pick_pose = None
        if wrist.points_tool is None or len(wrist.points_tool) == 0:
            result.pick_error = 'no stereo cloud points on the object mask'
            return result
        progress('Building shape image in the tool0 frame ...')
        try:
            shape_result = detect_shape_grasp(
                wrist.points_tool,
                size=self._shape_param('shape_image_size', 128),
                height_range=self._shape_param('shape_height_range', 0.03),
                epsilon_fraction=float(self.shape_contour_epsilon),
                max_opening=self._shape_param('shape_max_opening', 0.045),
                threshold=int(getattr(self, 'shape_pixel_threshold', 128)),
                close_iterations=self._shape_param('shape_close_iterations', 2),
                center_weight=self.shape_center_weight)
        except ValueError as error:
            result.pick_error = str(error)
            return result
        self._apply_joint_scoring(shape_result)
        result.shape_result = shape_result
        selected = shape_result.selected
        if selected is None:
            result.pick_error = (
                f'no grasp candidate within '
                f'{self._shape_param("shape_max_opening", 0.045) * 1000:.0f} mm opening '
                f'({shape_result.rejected_long} rejected as too wide, '
                f'{len(shape_result.candidates)} candidates)')
            return result
        progress('Scoring shape grasp candidates ...')
        try:
            result.pick = compute_shape_pick_pose(
                wrist.points_object_base, wrist.points_tool, *wrist.tool_pose,
                selected.center_tool, selected.angle_tool,
                self.detection.yaw if self.detection is not None else 0.0,
                radius=self._shape_param('pick_radius', 0.02),
                z_percentile=self._shape_param('z_percentile', 95.0))
        except ValueError as error:
            result.pick_error = str(error)
        else:
            self.node.publish_pick(result.pick.position, result.pick.yaw)
        self.pick_pose = result.pick
        return result

    def detect_grasp(self, progress=lambda text: None):
        """Detect a grasp rectangle on the object matched in the last wrist image and turn
        it into a pick pose with the stereo cloud."""
        wrist = self.wrist
        if wrist is None:
            raise RosError('No wrist image matched yet')
        if self.grasp_model == 'shape_contours':
            return self.detect_shape_grasp(progress)
        from object_grasping.grasp_detection import GRASP_MODELS, fit_opening
        detector = self._grasp_detector(progress)
        progress(f'Detecting a grasp in the wrist image ({GRASP_MODELS[self.grasp_model]}) ...')
        p = self.node.p
        result = GraspResult(wrist.image, wrist.correspondence)
        self.pick_pose = None
        result.grasp = detector.predict(wrist.image, wrist.correspondence.mask,
                                        margin=p('grasp_crop_margin'))
        if result.grasp is None:
            return result
        if p('grasp_fit_opening'):
            result.grasp = fit_opening(result.grasp, wrist.correspondence.mask)
        try:
            result.pick = compute_pick_pose(
                wrist.cloud, *wrist.camera_pose, wrist.K, wrist.correspondence.mask,
                result.grasp.center,
                result.grasp.angle, self.detection.yaw, radius=p('pick_radius'),
                z_percentile=p('z_percentile'))
        except ValueError as error:
            result.pick_error = str(error)
        else:
            self.node.publish_pick(result.pick.position, result.pick.yaw)
        self.pick_pose = result.pick
        return result

    def _pose_label(self, xyz):
        link = self.node.p('tool_frame')
        return f'{link} at ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f})'

    def pick(self, progress=lambda text: None, stop=None):
        """Open the claw, descend through the pick pose, close the claw and lift.

        If the pose above the pick pose has no IK solution only because of
        its height (the joint_slider limit), it is lowered as little as
        possible -- never below the pick pose itself -- instead of failing,
        and the same lowered pose is used for the lift.
        """
        check_stop(stop)
        pick = self.pick_pose
        if pick is None:
            raise RosError('No pick pose yet')
        node = self.node
        p = node.p
        requested_above = pick.position + np.array([0.0, 0.0, p('pick_approach')])
        below = pick.position - np.array([0.0, 0.0, p('pick_depth')])
        self.above_pick_height_lowered = False
        self.above_pick_note = ''
        above, above_branches, lowered, slider_only = self._lower_until_reachable(
            requested_above, pick.yaw, float(pick.position[2]), stop=stop)
        check_stop(stop)
        if not above_branches:
            if slider_only:
                raise RosError(
                    'The pose above the pick pose could not be reached only because of '
                    'its height (joint_slider limit), even at the pick pose height')
            raise RosError('The pose above the pick pose is unreachable')
        if lowered:
            self.above_pick_height_lowered = True
            self.above_pick_note = (
                f'Above-pick pose lowered from {requested_above[2]:.3f} m to '
                f'{above[2]:.3f} m: the requested pose could not be reached only '
                f'because of its height (joint_slider limit); now '
                f'{(above[2] - pick.position[2]) * 100:.1f} cm above the pick pose')
            progress(f'{self.above_pick_note} ...')
            try:
                node.get_logger().warning(self.above_pick_note)
            except Exception:
                pass
        below_branches = node.compute_ik_branches(node.tool_pose(below, pick.yaw))
        check_stop(stop)
        if not below_branches:
            raise RosError('The pose below the pick pose is unreachable')
        selected = select_common_branch((above_branches, below_branches), node.elbow_sign())
        if selected is None:
            raise RosError('Cannot reach the poses above and below the pick pose in the same '
                           'SCARA elbow configuration')
        elbow_sign, (above_joints, below_joints) = selected
        progress('Opening the claw ...')
        node.set_claw(p('claw_open'), stop=stop)
        progress('Moving above the object ...')
        node.move_joints(above_joints, self._pose_label(above), stop=stop)
        progress('Moving down ...')
        node.move_joints(below_joints, self._pose_label(below), elbow_sign=elbow_sign, stop=stop)
        progress('Closing the claw ...')
        closed = node.set_claw(p('claw_closed'), stop=stop)
        progress('Lifting ...')
        node.move_joints(above_joints, self._pose_label(above), elbow_sign=elbow_sign, stop=stop)
        return closed

    def release(self, progress=lambda text: None, stop=None):
        progress('Opening the claw ...')
        return self.node.set_claw(self.node.p('claw_open'), stop=stop)

    def detect_and_pick(self, image, crop, prompt, progress=lambda text: None,
                        stage=lambda name, result: None, stop=None):
        """Run detection, motion stereo, grasp estimation and pick as one job."""
        self.wrist = None
        self.pick_pose = None
        try:
            detection = self.detect(image, crop, prompt, progress, stop=stop)
            stage('detection', detection)
            check_stop(stop)
            grasp = self.move_to_pregrasp_and_match(progress, stage=stage, stop=stop)
            stage('grasp', grasp)
            check_stop(stop)
            if grasp.pick is None:
                reason = grasp.pick_error or 'no grasp detected in the wrist image'
                raise RosError(f'No pick pose: {reason}')
            return self.pick(progress, stop=stop)
        finally:
            # Keep the display result, but don't allow a retry from the old stereo views.
            self.wrist = None
            self.pick_pose = None

    def search_view(self, progress=lambda text: None, stop=None):
        """Tilt the Kinect so that it sees tables and objects in front of the robot."""
        progress('Tilting the Kinect ...')
        return self.node.tilt_kinect(self.node.p('search_tilt'), stop=stop)

    def detect(self, image, crop, prompt, progress=lambda text: None, stop=None, choose=None):
        """Segment prompt in the crop (x, y, w, h) of the frozen image and compute targets."""
        self.clear_table()
        self.prompt = prompt
        return self._detect(image, crop, prompt, progress, stop, choose)

    def _detect(self, image, crop, prompt, progress, stop, choose=None):
        """choose: gives the index of the instance to use, by default the best score."""
        self.detection = None
        self.wrist = self.pick_pose = None
        check_stop(stop)
        progress('Waiting for a depth image ...')
        depth, depth_header = self.node.grab_depth()
        K, _ = self.node.camera_matrix()
        depth_m = depth_to_meters(depth)
        h, w = image.shape[:2]
        if depth_m.shape != (h, w):
            K = K.copy()
            K[0] *= w / depth_m.shape[1]
            K[1] *= h / depth_m.shape[0]
            depth_m = cv2.resize(depth_m, (w, h), interpolation=cv2.INTER_NEAREST)

        x, y, cw, ch = crop
        progress(f'Detecting "{prompt}" ...')
        segmentation = self.node.detect_object(
            np.ascontiguousarray(image[y:y + ch, x:x + cw]), prompt, stop=stop)
        check_stop(stop)
        if len(segmentation.scores) == 0:
            raise RosError(f'No "{prompt}" found in the crop')
        self.detection = Detection(
            image=image, crop=crop, masks=segmentation.masks, scores=segmentation.scores,
            boxes=segmentation.boxes, depth_m=depth_m, K=K,
            camera_frame=depth_header.frame_id, stamp=depth_header.stamp)
        self._select(choose(self.detection) if choose else 0)
        return self.detection

    def select(self, index):
        """Use instance index as the object and (re)compute and publish its grasp targets."""
        if not self.arrived:  # at the table, the robot stays there for another object too
            self.clear_table()
        return self._select(index)

    def _select(self, index):
        self.wrist = self.pick_pose = None
        detection = self.detection
        detection.selected = index
        detection.targets = None
        p = self.node.p
        points = mask_to_points(detection.mask, detection.depth_m, detection.K,
                                detection.crop[:2])
        if len(points) == 0:
            raise RosError('The selected mask has no valid depth')
        rotation, translation = self.node.lookup(p('base_frame'), detection.camera_frame,
                                                 detection.stamp)
        detection.camera_pose = rotation, translation
        detection.points = transform_points(points, rotation, translation)
        detection.targets = compute_grasp_targets(
            detection.points, z_percentile=p('z_percentile'), pregrasp_offset=p('pregrasp_offset'))
        detection.yaw = p('pregrasp_yaw')
        if self.arrived:
            detection.offset = detection.points.mean(axis=0) - self._stored_position()
        self.node.publish_targets(detection.targets.preliminary, detection.targets.pre_grasp,
                                  detection.yaw)
        return detection

    def clear_table(self):
        self.arrived = False
        if self.table is not None or self.map_table is not None:
            self.table = self.map_table = self.map_pose = self.dock = None
            self.node.publish_table(None)

    def find_table(self, progress=lambda text: None):
        """Find the table below the detected object in a new image of the depth camera.

        The robot must not have moved since the detection. Everything is found in the base
        frame; without a map only the dock pose is not possible.
        """
        self.clear_table()
        detection = self.detection
        if detection is None or detection.targets is None:
            raise RosError('Detect an object first')
        progress('Waiting for the depth camera ...')
        points, header = self.node.grab_point_image()
        rotation, translation = self.node.lookup(
            self.node.p('base_frame'), header.frame_id, header.stamp)
        map_pose = None
        try:
            map_pose = self.node.base_in_map(header.stamp)
        except RosError as error:
            self.map_error = str(error)
        progress('Finding the table ...')
        try:
            table = find_table(transform_points(points, rotation, translation),
                               detection.points, translation)
        except TableError as error:
            raise RosError(str(error)) from error
        self.table = table
        if map_pose is not None:
            self.map_pose, self.map_table = map_pose, table.transformed(*map_pose)
        self.node.publish_table(table)
        return table

    def find_dock_pose(self, progress=lambda text: None):
        """Choose the table edge and the robot pose in the map from which the arm reaches the
        object. Nothing moves."""
        if self.table is None:
            raise RosError('Find the table first')
        if self.dock is not None:
            self.dock = None
            self.node.publish_table(self.table)
        if self.map_table is None:
            raise RosError('The robot position in the map was not known at "Find table". Start '
                           f'the localization and find the table again. {self.map_error}')
        node, p = self.node, self.node.p
        progress('Reading the costmap ...')
        self._check_not_moved()
        costmap = node.grab_costmap()
        try:
            dock = choose_dock_pose(
                self.map_table, node.footprint(), costmap, p('dock_min_edge_distance'),
                p('standoff_object_distance'), p('max_edge_distance'),
                p('object_lateral_offset'))
        except TableError as error:
            raise RosError(str(error)) from error
        self.dock = dock
        node.publish_table(self.map_table, dock)
        return dock

    def drive_and_dock(self, progress=lambda text: None, stop=None):
        """Drive to the dock pose with the Kinect looking straight down and check with the
        localization that the robot is there; returns a table.Arrival.

        From the start of the drive on, only the table and the object in the map are kept. If
        it fails after that, they are cleared too.
        """
        if self.dock is None:
            raise RosError('Choose the dock pose first')
        node, dock = self.node, self.dock
        footprint = node.footprint()
        progress('Checking the arm and the way ...')
        node.check_arm_folded()
        self._check_not_moved()
        obstacle = node.grab_costmap().obstacle_in(dock.drive_area(footprint))
        if obstacle:
            raise RosError(f'The dock pose is no longer free: {obstacle}. Press "2 Dock pose" '
                           'again')
        check_stop(stop)
        progress('Tilting the Kinect straight down ...')
        node.tilt_kinect(node.p('docked_tilt'), stop=stop)
        self._check_not_moved()
        self.detection = self.table = self.map_pose = None  # relative to the old robot pose
        self.wrist = self.pick_pose = None
        progress('Driving to the table and docking ...' if dock.docked else
                 'Driving to the table ...')
        try:
            node.drive_to(dock.x, dock.y, dock.yaw,
                          node.p('dock_behavior_tree') if dock.docked else '', stop=stop)
            arrival = dock.arrival(*node.robot_pose(node.p('map_frame')), footprint,
                                   self.map_table.object_position)
            problem = dock.arrival_problem(arrival)
            if problem:
                raise RosError(f'The navigation reported success, but the robot is not in place: '
                               f'{problem}')
        except Exception:
            self.clear_table()
            raise
        self.arrived = True
        return arrival

    def _stored_position(self):
        """The object position in the map as seen from the robot at map_pose."""
        rotation, translation = self.map_pose
        return (self.map_table.object_position - translation) @ rotation

    def detect_again(self, progress=lambda text: None, stage=lambda name, result: None,
                     stop=None):
        """Detect the object from above in a window around its stored position. Several hits:
        the closest one counts. After a failure this can be repeated."""
        if not self.arrived:
            raise RosError('Drive to the table first')
        node, p = self.node, self.node.p
        self.detection = self.wrist = self.pick_pose = None
        progress('Checking the arm and the robot position ...')
        node.check_arm_folded()  # else it hides the object
        problem = self.dock.arrival_problem(self.dock.arrival(
            *node.robot_pose(p('map_frame')), node.footprint(), self.map_table.object_position))
        if problem:
            raise RosError(f'The robot is no longer in place at the table: {problem}')
        progress('Tilting the Kinect straight down ...')
        node.tilt_kinect(p('docked_tilt'), stop=stop)
        frame = node.kinect.latest()
        self.map_pose = node.base_in_map(frame.header.stamp)
        stored = self._stored_position()
        # Through the color camera: the depth camera sees more and has another position
        rotation, translation = node.lookup(
            p('base_frame'), frame.header.frame_id, frame.header.stamp)
        height, width = frame.image.shape[:2]
        K, (info_height, info_width) = node.camera_matrix()
        K = np.diag((width / info_width, height / info_height, 1.0)) @ K
        size = p('redetect_window')
        window = object_window((stored - translation) @ rotation, K, size, width, height)
        if window is None:
            raise RosError('The stored object position is outside the Kinect image')
        stage('window', (frame.image, window))

        def closest(detection):
            rotation, translation = node.lookup(
                p('base_frame'), detection.camera_frame, detection.stamp)
            found = [mask_to_points(mask, detection.depth_m, detection.K, window[:2])
                     for mask in detection.masks]
            offsets = [transform_points(points, rotation, translation).mean(axis=0) - stored
                       if len(points) else np.full(3, np.inf) for points in found]
            distances = np.linalg.norm(offsets, axis=1)
            index = int(np.argmin(distances))
            if not np.isfinite(distances[index]):
                raise RosError('The found object has no valid depth')
            # The window is wider for what lies lower, e.g. on the floor
            if np.abs(offsets[index]).max() > size:
                raise RosError(f'The closest "{self.prompt}" is {distances[index]:.2f} m from the '
                               'stored position')
            return index

        try:
            return self._detect(frame.image, window, self.prompt, progress, stop, closest)
        except Exception:
            self.detection = None
            raise

    def _check_not_moved(self):
        """The table is only known relative to the robot, and in the map only as well as the
        localization was then."""
        old_rotation, old_translation = self.map_pose
        rotation, translation = self.node.base_in_map()
        distance = float(np.linalg.norm((translation - old_translation)[:2]))
        turn = old_rotation.T @ rotation
        angle = abs(float(np.arctan2(turn[1, 0], turn[0, 0])))
        if distance > self.node.p('max_moved_distance') or angle > self.node.p('max_moved_angle'):
            raise RosError(f'The robot has moved by {distance:.2f} m and {np.degrees(angle):.0f} '
                           'deg in the map since the object was seen. Detect it again')

    def _move_joints_and_settle(self, joints, what, settle_s, elbow_sign=None, stop=None):
        self.node.move_joints(joints, what, elbow_sign=elbow_sign, stop=stop)
        settle = time.monotonic() + settle_s
        delay = max(0.0, settle - time.monotonic())
        if stop is None:
            time.sleep(delay)
        else:
            stop.wait(delay)
        return self.node.capture_wrist(settle)

    def _param_or(self, name, default):
        try:
            return self.node.p(name)
        except Exception:
            return default

    def _slider_only_failure(self, xyz, yaw):
        """True/False if the pose fails IK only due to joint_slider, None if unknown.

        True when the analytical SCARA model puts the required slider value
        outside its limits (height is the only thing the slider depends on).
        Without a diagnosis, a reachable lowered pose (same x/y/yaw) also
        proves the failure was height-only, so None lets the caller probe.
        """
        diagnose = getattr(self.node, 'slider_diagnosis', None)
        if diagnose is None:
            return None
        try:
            diagnosis = diagnose(self.node.tool_pose(xyz, yaw))
        except Exception:
            return None
        if diagnosis is None:
            return None
        required, (low, high) = diagnosis
        return not (low <= required <= high)

    def _lower_until_reachable(self, xyz, yaw, floor_z, stop=None):
        """IK branches for xyz, lowering only its height towards floor_z if needed.

        Returns (xyz_used, branches, lowered, slider_only): xyz_used is xyz
        itself when reachable as requested; otherwise the highest height at
        or above floor_z (bisected towards the joint_slider limit) with an IK
        solution, and lowered=True. branches is empty when no height down to
        floor_z is reachable. slider_only is True/False when the original
        failure is known to be (not) a pure height failure, else None.
        """
        node = self.node
        requested = np.asarray(xyz, dtype=np.float64)
        branches = node.compute_ik_branches(node.tool_pose(requested, yaw))
        if branches:
            return requested, branches, False, False
        slider_only = self._slider_only_failure(requested, yaw)
        if slider_only is False or floor_z >= requested[2] - 1e-9:
            return requested, {}, False, slider_only
        # Probe downwards in 5 mm steps, then refine the highest reachable
        # height by bisection between the last unreachable and first reachable z.
        steps = []
        z = requested[2] - 0.005
        while z > floor_z + 1e-9:
            steps.append(z)
            z -= 0.005
        steps.append(float(floor_z))
        reachable_z, reachable_branches = None, None
        last_failed_z = requested[2]
        for probe_z in steps:
            check_stop(stop)
            trial = requested.copy()
            trial[2] = probe_z
            branches = node.compute_ik_branches(node.tool_pose(trial, yaw))
            if branches:
                reachable_z, reachable_branches = probe_z, branches
                break
            last_failed_z = probe_z
        if reachable_z is None:
            return requested, {}, False, slider_only
        low, high = reachable_z, last_failed_z  # reachable at low, unreachable at high
        for _ in range(5):
            mid = 0.5 * (low + high)
            trial = requested.copy()
            trial[2] = mid
            branches = node.compute_ik_branches(node.tool_pose(trial, yaw))
            if branches:
                low, reachable_branches = mid, branches
            else:
                high = mid
        lowered = requested.copy()
        lowered[2] = low
        return lowered, reachable_branches, True, True

    def _build_stereo_plan(self, pre_grasp, yaw, offset, start_sign, second_branches, stop):
        """Stereo plan at one pre-grasp height, or None if branches don't share an elbow."""
        node = self.node
        first_candidates = []
        for signed_offset in (offset, -offset):
            check_stop(stop)
            first_xyz = pre_grasp + tool_down_offset(yaw, (0.0, signed_offset, 0.0))
            first_branches = node.compute_ik_branches(node.tool_pose(first_xyz, yaw))
            first_candidates.append((signed_offset, first_xyz, first_branches))
        plan = select_stereo_plan(first_candidates, second_branches, start_sign)
        if plan is None:
            return None
        plan.second_xyz = np.asarray(pre_grasp, dtype=np.float64)
        elbow = node.p('elbow_joint')
        node.get_logger().info(
            f'Stereo IK plan: start_sign={start_sign:+d}, chosen_sign={plan.elbow_sign:+d} '
            f'(flipped={plan.flipped}), offset={plan.offset * 100:+.1f} cm, '
            f'first {elbow}={plan.first_joints[elbow]:+.3f}, '
            f'second {elbow}={plan.second_joints[elbow]:+.3f}')
        return plan

    def plan_stereo_moves(self, pre_grasp, yaw, offset, stop=None, object_z=None):
        """Precompute IK for both stereo poses in a single shared SCARA elbow configuration.

        Prefers the robot's starting elbow sign across both offset directions (+offset, -offset)
        before falling back to the flipped elbow sign (so any flip happens only before the first
        stereo pose, never between the two stereo poses).

        If the requested pre-grasp pose has no IK solution only because of its
        height (the prismatic joint_slider limit), the pre-grasp is lowered
        towards the object -- at most down to pregrasp_min_offset (default
        5 cm) above object_z -- preferring the highest reachable height, i.e.
        sticking to the requested pregrasp_offset whenever possible. The
        returned plan then has height_lowered=True.
        """
        node = self.node
        requested = np.asarray(pre_grasp, dtype=np.float64)
        self.pregrasp_height_lowered = False
        self.pregrasp_note = ''
        start_sign = node.elbow_sign()
        second_branches = node.compute_ik_branches(node.tool_pose(requested, yaw))
        if second_branches:
            plan = self._build_stereo_plan(
                requested, yaw, offset, start_sign, second_branches, stop)
            if plan is None:
                raise RosError(
                    'Cannot reach both stereo poses in the same SCARA elbow configuration')
            plan.requested_second_xyz = requested.copy()
            return plan

        # No IK at the requested height: only a slider (height) failure may be
        # fixed by lowering; anything else stays unreachable.
        min_offset = float(self._param_or('pregrasp_min_offset', 0.05))
        if object_z is None:
            targets = self.detection.targets if self.detection is not None else None
            object_z = None if targets is None else float(targets.preliminary[2])
        if object_z is None:
            if self._slider_only_failure(requested, yaw):
                raise RosError(
                    'The pre-grasp pose could not be reached only because of its height '
                    '(joint_slider limit)')
            raise RosError('The pre-grasp pose is unreachable')
        floor_z = float(object_z) + min_offset
        lowered, reachable_branches, was_lowered, slider_only = \
            self._lower_until_reachable(requested, yaw, floor_z, stop=stop)
        if was_lowered:
            plan = self._build_stereo_plan(
                lowered, yaw, offset, start_sign, reachable_branches, stop)
            if plan is not None:
                plan.height_lowered = True
                plan.requested_second_xyz = requested.copy()
                self.pregrasp_height_lowered = True
                self.pregrasp_note = (
                    f'Pre-grasp lowered from {requested[2]:.3f} m to {lowered[2]:.3f} m: '
                    f'the requested pose could not be reached only because of its height '
                    f'(joint_slider limit); now {lowered[2] - float(object_z):.2f} m '
                    f'above the object')
                node.get_logger().warning(self.pregrasp_note)
                return plan
        lowest = np.array([requested[0], requested[1], floor_z])
        # With the slider in range there, the object is out of reach sideways or ahead as well
        if slider_only and self._slider_only_failure(lowest, yaw) is not False:
            raise RosError(
                'The pre-grasp pose could not be reached only because of its height '
                f'(joint_slider limit), even {min_offset * 100:.0f} cm above the object')
        raise RosError('The pre-grasp pose is unreachable')

    def _plan_stereo(self, progress, stop):
        """Plan both stereo poses above the detected object and announce the first move;
        returns (StereoPlan, pre-grasp xyz)."""
        detection = self.detection
        if detection is None or detection.targets is None:
            raise RosError('Nothing detected yet')
        node = self.node
        p = node.p
        self.wrist = None
        self.pick_pose = None
        check_stop(stop)
        pre_grasp = detection.targets.pre_grasp
        if getattr(detection.targets, 'height_lowered', False) and \
                getattr(detection.targets, 'pre_grasp_requested', None) is not None:
            pre_grasp = detection.targets.pre_grasp_requested
        progress('Calculating IK for both stereo poses ...')
        plan = self.plan_stereo_moves(
            pre_grasp, detection.yaw, p('stereo_offset'), stop=stop,
            object_z=float(detection.targets.preliminary[2]))
        if plan.second_xyz is not None:
            pre_grasp = np.asarray(plan.second_xyz, dtype=np.float64)
        if plan.height_lowered:
            progress(f'{self.pregrasp_note} ...')
            detection.targets.pre_grasp_requested = np.asarray(
                plan.requested_second_xyz, dtype=np.float64)
            detection.targets.pre_grasp = pre_grasp.copy()
            detection.targets.height_lowered = True
            try:
                node.publish_targets(detection.targets.preliminary, pre_grasp, detection.yaw)
            except Exception:
                pass
        flip_note = ' (flipping elbow before first stereo pose)' if plan.flipped else ''
        height_note = ' (pre-grasp lowered, joint_slider height limit)' \
            if plan.height_lowered else ''
        progress(
            f'Moving to the first stereo view ({plan.offset * 100:+.0f} cm along tool y)'
            f'{flip_note}{height_note} ...')
        return plan, pre_grasp

    def move_to_first_stereo_pose(self, progress=lambda text: None, stop=None):
        """Only the first move of move_to_pregrasp_and_match, without cameras and claw; returns
        a FirstStereoPose."""
        if self.detection is None or self.detection.targets is None:
            raise RosError('Nothing detected yet')
        if self.map_pose is not None:
            self._check_not_moved()
        x, y, z = self.detection.targets.preliminary
        try:
            plan, _ = self._plan_stereo(progress, stop)
        except RosError as error:
            raise RosError(f'No arm motion to the object at x {x:.3f}, y {y:.3f}, z {z:.3f} m '
                           f'from the robot: {error}') from error
        self.node.move_joints(plan.first_joints, self._pose_label(plan.first_xyz), stop=stop)
        settle_s = self.node.p('stereo_settle_s')
        time.sleep(settle_s) if stop is None else stop.wait(settle_s)
        position = self.node.tool_position()
        error = float(np.linalg.norm(position - plan.first_xyz))
        if error > MAX_TOOL_ERROR:
            raise RosError(f'The arm stopped {error * 1000:.0f} mm from the first stereo pose')
        return FirstStereoPose(plan, error, float(position[2] - z), self.pregrasp_note)

    def move_to_pregrasp_and_match(self, progress=lambda text: None,
                                   stage=lambda name, result: None, stop=None):
        """Take motion stereo views from an offset pose and the pre-grasp pose, find the
        object in the wrist image there, detect a grasp on it and compute the pick pose."""
        plan, pre_grasp = self._plan_stereo(progress, stop)
        detection, node = self.detection, self.node
        p = node.p
        settle_s = p('stereo_settle_s')
        self._move_joints_and_settle(
            plan.first_joints, self._pose_label(plan.first_xyz), settle_s, stop=stop)
        check_stop(stop)
        node.trigger_stereo_first()
        progress('Moving to pre-grasp ...')
        frame = self._move_joints_and_settle(
            plan.second_joints, self._pose_label(pre_grasp), settle_s,
            elbow_sign=plan.elbow_sign, stop=stop)
        check_stop(stop)
        progress('Computing the stereo cloud ...')
        cloud_msg = node.trigger_stereo_second()
        cloud = read_points_numpy(cloud_msg, field_names=('x', 'y', 'z'), skip_nans=True)
        cloud = transform_points(cloud.astype(np.float64), *node.lookup(
            p('base_frame'), cloud_msg.header.frame_id, cloud_msg.header.stamp))
        camera_pose = node.lookup(p('base_frame'), frame.header.frame_id, frame.header.stamp)
        tool_pose = node.lookup(p('base_frame'), p('tool_frame'), frame.header.stamp)
        progress('Matching the object in the wrist image ...')
        correspondence = node.match_correspondence(
            detection.crop_image, detection.mask, frame.image, stop=stop)
        stage('correspondence', GraspResult(
            frame.image, correspondence, pregrasp_note=self.pregrasp_note))
        check_stop(stop)
        K = node.wrist_camera_matrix()
        points_object_base = points_in_mask(cloud, *camera_pose, K, correspondence.mask)
        base_in_tool = node.lookup(p('tool_frame'), p('base_frame'), frame.header.stamp)
        points_tool = transform_points(points_object_base, *base_in_tool)
        self.wrist = WristView(
            frame.image, correspondence, cloud, camera_pose, K,
            tool_pose=tool_pose, points_object_base=points_object_base,
            points_tool=points_tool)
        result = self.detect_grasp(progress)
        result.pregrasp_note = self.pregrasp_note
        check_stop(stop)
        return result

    def reset_arm(self, progress=lambda text: None, stop=None):
        """Release the claw first, only then move the arm to the reset pose."""
        self.release(progress, stop=stop)
        check_stop(stop)
        progress('Moving the arm to the reset pose ...')
        self.node.move_reset(stop=stop)
