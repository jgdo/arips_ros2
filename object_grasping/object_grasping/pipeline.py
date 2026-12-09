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
    compute_grasp_targets, compute_pick_pose, depth_to_meters, mask_to_points,
    transform_points)
from object_grasping.ros_interface import RosError, check_stop, tool_down_offset
from object_grasping.scara_ik import select_common_branch, select_stereo_plan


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


@dataclass
class GraspResult:
    image: np.ndarray
    correspondence: object
    grasp: object = None
    pick: object = None
    pick_error: str = ''


class GraspPipeline:
    def __init__(self, node):
        self.node = node
        self.grasp_detectors = {}
        self.grasp_model = node.p('grasp_model')
        self.detection = None
        self.wrist = None  # WristView of the last pre-grasp move
        self.pick_pose = None

    def load_models(self, progress=lambda text: None):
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

    def detect_grasp(self, progress=lambda text: None):
        """Detect a grasp rectangle on the object matched in the last wrist image and turn
        it into a pick pose with the stereo cloud."""
        wrist = self.wrist
        if wrist is None:
            raise RosError('No wrist image matched yet')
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
        """Open the claw, descend through the pick pose, close the claw and lift."""
        check_stop(stop)
        pick = self.pick_pose
        if pick is None:
            raise RosError('No pick pose yet')
        node = self.node
        p = node.p
        above = pick.position + np.array([0.0, 0.0, p('pick_approach')])
        below = pick.position - np.array([0.0, 0.0, p('pick_depth')])
        above_branches = node.compute_ik_branches(node.tool_pose(above, pick.yaw))
        check_stop(stop)
        if not above_branches:
            raise RosError('The pose above the pick pose is unreachable')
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

    def detect(self, image, crop, prompt, progress=lambda text: None, stop=None):
        """Segment prompt in the crop (x, y, w, h) of the frozen image and compute targets."""
        self.detection = None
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
        self.select(0)
        return self.detection

    def select(self, index):
        """Use instance index as the object and (re)compute and publish its grasp targets."""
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
        detection.targets = compute_grasp_targets(
            transform_points(points, rotation, translation),
            z_percentile=p('z_percentile'), pregrasp_offset=p('pregrasp_offset'))
        detection.yaw = p('pregrasp_yaw')
        self.node.publish_targets(detection.targets.preliminary, detection.targets.pre_grasp,
                                  detection.yaw)
        return detection

    def _move_joints_and_settle(self, joints, what, settle_s, elbow_sign=None, stop=None):
        self.node.move_joints(joints, what, elbow_sign=elbow_sign, stop=stop)
        settle = time.monotonic() + settle_s
        delay = max(0.0, settle - time.monotonic())
        if stop is None:
            time.sleep(delay)
        else:
            stop.wait(delay)
        return self.node.capture_wrist(settle)

    def plan_stereo_moves(self, pre_grasp, yaw, offset, stop=None):
        """Precompute IK for both stereo poses in a single shared SCARA elbow configuration.

        Prefers the robot's starting elbow sign across both offset directions (+offset, -offset)
        before falling back to the flipped elbow sign (so any flip happens only before the first
        stereo pose, never between the two stereo poses).
        """
        node = self.node
        start_sign = node.elbow_sign()
        second_branches = node.compute_ik_branches(node.tool_pose(pre_grasp, yaw))
        if not second_branches:
            raise RosError('The pre-grasp pose is unreachable')
        first_candidates = []
        for signed_offset in (offset, -offset):
            check_stop(stop)
            first_xyz = pre_grasp + tool_down_offset(yaw, (0.0, signed_offset, 0.0))
            first_branches = node.compute_ik_branches(node.tool_pose(first_xyz, yaw))
            first_candidates.append((signed_offset, first_xyz, first_branches))
        plan = select_stereo_plan(first_candidates, second_branches, start_sign)
        if plan is None:
            raise RosError(
                'Cannot reach both stereo poses in the same SCARA elbow configuration')
        elbow = node.p('elbow_joint')
        node.get_logger().info(
            f'Stereo IK plan: start_sign={start_sign:+d}, chosen_sign={plan.elbow_sign:+d} '
            f'(flipped={plan.flipped}), offset={plan.offset * 100:+.1f} cm, '
            f'first {elbow}={plan.first_joints[elbow]:+.3f}, '
            f'second {elbow}={plan.second_joints[elbow]:+.3f}')
        return plan

    def move_to_pregrasp_and_match(self, progress=lambda text: None,
                                   stage=lambda name, result: None, stop=None):
        """Take motion stereo views from an offset pose and the pre-grasp pose, find the
        object in the wrist image there, detect a grasp on it and compute the pick pose."""
        detection = self.detection
        if detection is None or detection.targets is None:
            raise RosError('Nothing detected yet')
        node = self.node
        p = node.p
        self.wrist = None
        self.pick_pose = None
        check_stop(stop)
        pre_grasp = detection.targets.pre_grasp
        offset, settle_s = p('stereo_offset'), p('stereo_settle_s')
        progress('Calculating IK for both stereo poses ...')
        plan = self.plan_stereo_moves(pre_grasp, detection.yaw, offset, stop=stop)
        flip_note = ' (flipping elbow before first stereo pose)' if plan.flipped else ''
        progress(
            f'Moving to the first stereo view ({plan.offset * 100:+.0f} cm along tool y)'
            f'{flip_note} ...')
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
        progress('Matching the object in the wrist image ...')
        correspondence = node.match_correspondence(
            detection.crop_image, detection.mask, frame.image, stop=stop)
        stage('correspondence', GraspResult(frame.image, correspondence))
        check_stop(stop)
        self.wrist = WristView(frame.image, correspondence, cloud, camera_pose,
                               node.wrist_camera_matrix())
        result = self.detect_grasp(progress)
        check_stop(stop)
        return result

    def reset_arm(self, progress=lambda text: None, stop=None):
        progress('Moving the arm to the reset pose ...')
        self.node.move_reset(stop=stop)
