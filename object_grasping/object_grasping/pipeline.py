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
from object_grasping.ros_interface import IkError, RosError, tool_down_offset


@dataclass
class Detection:
    image: np.ndarray  # frozen full Kinect RGB image
    crop: tuple  # (x, y, w, h) in the full image
    masks: np.ndarray  # NxHxW bool in crop coordinates
    scores: np.ndarray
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
        self.segmenter = None
        self.matcher = None
        self.grasp_detectors = {}
        self.grasp_model = node.p('grasp_model')
        self.detection = None
        self.wrist = None  # WristView of the last pre-grasp move
        self.pick_pose = None

    def load_models(self, progress=lambda text: None):
        self._load_segmenter(progress)
        self._load_matcher(progress)
        self._grasp_detector(progress)

    def _load_segmenter(self, progress):
        if self.segmenter is None:
            progress('Loading SAM3-LiteText ...')
            from object_grasping.segmentation import Sam3LiteTextSegmenter
            p = self.node.p
            self.segmenter = Sam3LiteTextSegmenter(
                p('sam3_model'), device=p('device'), threshold=p('sam3_threshold'))

    def _load_matcher(self, progress):
        if self.matcher is None:
            progress('Loading CCMP ...')
            from object_grasping.correspondence import CcmpMatcher
            p = self.node.p
            self.matcher = CcmpMatcher(p('ccmp_path'), device=p('device'),
                                       ttt_iters=p('ccmp_ttt_iters'))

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

    def pick(self, progress=lambda text: None):
        """Open the claw, descend through the pick pose, close the claw and lift."""
        pick = self.pick_pose
        if pick is None:
            raise RosError('No pick pose yet')
        node = self.node
        p = node.p
        above = pick.position + np.array([0.0, 0.0, p('pick_approach')])
        below = pick.position - np.array([0.0, 0.0, p('pick_depth')])
        for name, xyz in (('above', above), ('below', below)):
            try:
                node.compute_ik(node.tool_pose(xyz, pick.yaw))
            except IkError as error:
                raise RosError(f'The pose {name} the pick pose is unreachable ({error})')
        progress('Opening the claw ...')
        node.set_claw(p('claw_open'))
        progress('Moving above the object ...')
        node.move_tool_to(above, pick.yaw)
        progress('Moving down ...')
        node.move_tool_to(below, pick.yaw)
        progress('Closing the claw ...')
        closed = node.set_claw(p('claw_closed'))
        progress('Lifting ...')
        node.move_tool_to(above, pick.yaw)
        return closed

    def release(self, progress=lambda text: None):
        progress('Opening the claw ...')
        return self.node.set_claw(self.node.p('claw_open'))

    def detect(self, image, crop, prompt, progress=lambda text: None):
        """Segment prompt in the crop (x, y, w, h) of the frozen image and compute targets."""
        self.detection = None
        self._load_segmenter(progress)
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
        progress(f'Segmenting "{prompt}" ...')
        segmentation = self.segmenter.segment(
            np.ascontiguousarray(image[y:y + ch, x:x + cw]), prompt)
        if len(segmentation.scores) == 0:
            raise RosError(f'No "{prompt}" found in the crop')
        self.detection = Detection(
            image=image, crop=crop, masks=segmentation.masks, scores=segmentation.scores,
            depth_m=depth_m, K=K, camera_frame=depth_header.frame_id, stamp=depth_header.stamp)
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

    def _move_and_settle(self, xyz, yaw, settle_s):
        self.node.move_tool_to(xyz, yaw)
        settle = time.monotonic() + settle_s
        time.sleep(max(0.0, settle - time.monotonic()))
        return self.node.capture_wrist(settle)

    def move_to_pregrasp_and_match(self, progress=lambda text: None):
        """Take motion stereo views from an offset pose and the pre-grasp pose, find the
        object in the wrist image there, detect a grasp on it and compute the pick pose."""
        detection = self.detection
        if detection is None or detection.targets is None:
            raise RosError('Nothing detected yet')
        node = self.node
        p = node.p
        self.wrist = None
        self.pick_pose = None
        pre_grasp = detection.targets.pre_grasp
        try:
            node.compute_ik(node.tool_pose(pre_grasp, detection.yaw))
        except IkError as error:
            raise RosError(f'The pre-grasp pose is unreachable ({error})')
        offset, settle_s = p('stereo_offset'), p('stereo_settle_s')
        progress(f'Moving to the first stereo view ({offset * 100:+.0f} cm along tool y) ...')
        try:
            self._move_and_settle(
                pre_grasp + tool_down_offset(detection.yaw, (0.0, offset, 0.0)), detection.yaw,
                settle_s)
        except IkError:
            # the baseline direction does not matter for motion stereo
            progress(f'{offset * 100:+.0f} cm along tool y is unreachable, moving to the first '
                     f'stereo view at {-offset * 100:+.0f} cm ...')
            self._move_and_settle(
                pre_grasp + tool_down_offset(detection.yaw, (0.0, -offset, 0.0)), detection.yaw,
                settle_s)
        node.trigger_stereo_first()
        progress('Moving to pre-grasp ...')
        frame = self._move_and_settle(pre_grasp, detection.yaw, settle_s)
        progress('Computing the stereo cloud ...')
        cloud_msg = node.trigger_stereo_second()
        cloud = read_points_numpy(cloud_msg, field_names=('x', 'y', 'z'), skip_nans=True)
        cloud = transform_points(cloud.astype(np.float64), *node.lookup(
            p('base_frame'), cloud_msg.header.frame_id, cloud_msg.header.stamp))
        camera_pose = node.lookup(p('base_frame'), frame.header.frame_id, frame.header.stamp)
        self._load_matcher(progress)
        progress('Matching the object in the wrist image (CCMP) ...')
        correspondence = self.matcher.match(detection.crop_image, detection.mask, frame.image)
        self.wrist = WristView(frame.image, correspondence, cloud, camera_pose,
                               node.wrist_camera_matrix())
        return self.detect_grasp(progress)

    def reset_arm(self, progress=lambda text: None):
        progress('Moving the arm to the reset pose ...')
        self.node.move_reset()
