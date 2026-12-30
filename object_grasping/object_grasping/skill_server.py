"""Headless node that offers the steps of GraspPipeline as actions, for a language agent.

One skill runs at a time. Every skill that drives first folds the arm, without opening the claw,
and tilts the Kinect straight down; if that fails, the robot does not drive.
"""

import math
import signal
import threading
import time
import traceback

import cv2
import numpy as np
import rclpy
from arips_object_grasping_msgs.action import (
    DockAtObject, DriveToViewpoint, LocateObject, OpenClaw, PickObject, PrepareDrive, TiltKinect)
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.signals import SignalHandlerOptions

from object_grasping.geometry import mask_to_points, transform_points
from object_grasping.pipeline import GraspPipeline
from object_grasping.ros_interface import GraspNode, RosError, StopRequested, StopToken
from object_grasping.table import TableError
from object_grasping.viewpoint import ViewpointError, choose_viewpoint

SKILLS = {
    'prepare_drive': PrepareDrive,
    'tilt_kinect': TiltKinect,
    'drive_to_viewpoint': DriveToViewpoint,
    'locate_object': LocateObject,
    'dock_at_object': DockAtObject,
    'pick_object': PickObject,
    'open_claw': OpenClaw,
}
SUCCEEDED, ABORTED, CANCELED = 'succeeded', 'aborted', 'canceled'
STOP_TIMEOUT_S = 9.0
FOLD_RETRY_S = 1.0
TILT_RANGE = (-90.0, 0.0)  # [deg] limits of kinect_joint in the URDF
LOOKS_DOWN = -80.0  # [deg] from here on the Kinect sees only what is directly before the robot
FAR_FROM_EXPECTED = 0.5  # [m]
OUTLINE_GAP = 4  # [px] so that the outline does not hide a small object
# The pipeline names the buttons of grasp_ui
SKILL_TEXTS = (
    ('Press "Reset arm" first', 'Use prepare_drive first'),
    ('Press "2 Dock pose" again', 'Use dock_at_object again'),
    ('found in the crop', 'found in the Kinect image'),
    ('Find the table first', 'No table is known below the object, use locate_object first'),
    ('at "Find table"', 'at locate_object'),
    ('find the table again', 'use locate_object again'),
    ('Detect it again', 'Use locate_object again'),
)
# Stage of PickObject from the first words of a step of GraspPipeline.pick
PICK_STAGES = {'Moving down': 'grasp', 'Closing the claw': 'grasp', 'Lifting': 'lift'}


def declare_skill_parameters(node):
    node.declare_parameters(namespace='', parameters=[
        # The claw holds something if it stops between closed and open. An empty claw closes
        # below claw_hold_min [rad].
        ('claw_hold_min', 0.03),
        ('claw_hold_open_margin', 0.05),
        ('viewpoint_min_distance', 0.7),
        ('viewpoint_max_distance', 1.2),
        ('jpeg_quality', 85),
    ])


def skill_text(text):
    """An error of the pipeline with skill names instead of button names."""
    for old, new in SKILL_TEXTS:
        text = text.replace(old, new)
    return text



class SkillServer:
    """The skills without the action interface. A skill fills the result and returns the message
    of a success; it raises RosError, TableError or ViewpointError with the reason of a failure."""

    def __init__(self, node, pipeline):
        self.node = node
        self.pipeline = pipeline
        self._lock = threading.Lock()
        self._running = None  # (name, StopToken)

    def run(self, name, goal, result, progress, stop):
        """Run one skill; fills result.success and result.message, returns the outcome."""
        if not self._lock.acquire(blocking=False):
            running = self._running
            result.message = (f'Busy: {running[0] if running else "another skill"} is still '
                              'running, wait for it or cancel it')
            return ABORTED
        self._running = name, stop
        try:
            stop.check()
            result.message = getattr(self, name)(goal, result, progress, stop)
            result.success = True
            return SUCCEEDED
        except StopRequested as error:
            result.message = f'{error}. {self._after_stop()}'
            return CANCELED
        except (RosError, TableError, ViewpointError) as error:
            result.message = skill_text(str(error))
        except Exception as error:
            self.node.get_logger().error(f'{name}: {traceback.format_exc()}')
            result.message = f'Internal error: {type(error).__name__}: {error}'
        finally:
            self._running = None
            self._lock.release()
        return ABORTED

    def shutdown(self, timeout=STOP_TIMEOUT_S):
        """Stop the running skill; returns whether it has ended."""
        running = self._running
        if running is not None:
            running[1].request()
        ended = self._lock.acquire(timeout=timeout)
        return ended  # keeps the lock, so nothing new starts

    def _after_stop(self):
        try:
            self.node.check_arm_folded()
        except RosError:
            return 'The arm is not folded, use prepare_drive before driving'
        return 'The arm is folded'

    # ---- parts --------------------------------------------------------------------------

    def _is_holding(self, position=None):
        p = self.node.p
        if position is None:
            position = self.node.claw_position()
        return p('claw_hold_min') < position < p('claw_open') - p('claw_hold_open_margin')

    def _fold(self, progress, stop):
        """Never through reset_arm: that opens the claw first."""
        try:
            self.node.check_arm_folded()
            return
        except RosError:
            pass
        progress('Folding the arm')
        try:
            self.node.move_reset(stop=stop)
        except RosError as error:
            # Directly after a failed motion MoveIt refuses to start from a still moving arm
            self.node.get_logger().warning(f'{error}, trying again')
            stop.wait(FOLD_RETRY_S)
            self.node.move_reset(stop=stop)
        try:
            self.node.check_arm_folded()
        except RosError as error:
            raise RosError('The arm was moved, but is still not folded: '
                           + str(error).removesuffix('. Press "Reset arm" first')) from error

    def _prepare(self, progress, stop):
        """Raises unless the arm is folded and the Kinect looks straight down."""
        node = self.node
        self._fold(progress, stop)
        stop.check()
        if abs(node.kinect_tilt() - node.p('docked_tilt')) > node.p('tilt_tolerance'):
            progress('Tilting the Kinect straight down')
            node.tilt_kinect(node.p('docked_tilt'), stop=stop)
        stop.check()

    def _forget_object(self):
        """What was seen is only valid until the robot moves."""
        pipeline = self.pipeline
        pipeline.clear_table()
        pipeline.detection = pipeline.wrist = pipeline.pick_pose = None

    def _to_map(self, points, header):
        points = np.atleast_2d(np.asarray(points, dtype=np.float64))
        map_frame = self.node.p('map_frame')
        if header.frame_id in ('', map_frame):
            return points
        return transform_points(
            points, *self.node.lookup(map_frame, header.frame_id, header.stamp))

    def _map_header(self, header):
        header.frame_id = self.node.p('map_frame')
        header.stamp = self.node.get_clock().now().to_msg()

    def _fill_pose(self, message, pose):
        self._map_header(message.header)
        message.pose.position.x, message.pose.position.y = float(pose.x), float(pose.y)
        message.pose.orientation.z = math.sin(pose.yaw / 2.0)
        message.pose.orientation.w = math.cos(pose.yaw / 2.0)

    # ---- skills -------------------------------------------------------------------------

    def prepare_drive(self, goal, result, progress, stop):
        # Known also if folding fails
        result.holding = self._is_holding()
        self._prepare(progress, stop)
        result.holding = self._is_holding()
        return ('Ready to drive: the arm is folded and the Kinect looks straight down. The claw '
                + ('holds something' if result.holding else 'holds nothing')
                + f' (position {self.node.claw_position():.2f} rad)')

    def tilt_kinect(self, goal, result, progress, stop):
        low, high = TILT_RANGE
        result.tilt_deg = math.degrees(self.node.kinect_tilt())
        if not low <= goal.tilt_deg <= high:
            raise RosError(f'The Kinect tilts from {low:.0f} (straight down) to {high:.0f} deg '
                           f'(horizontal), {goal.tilt_deg:.0f} deg is not possible')
        progress(f'Tilting the Kinect to {goal.tilt_deg:.0f} deg')
        try:
            result.tilt_deg = math.degrees(
                self.node.tilt_kinect(math.radians(goal.tilt_deg), stop=stop))
        except RosError:
            result.tilt_deg = math.degrees(self.node.kinect_tilt())
            raise
        return f'The Kinect is tilted to {result.tilt_deg:.0f} deg'

    def drive_to_viewpoint(self, goal, result, progress, stop):
        node, p = self.node, self.node.p
        progress('Choosing a viewpoint')
        header = goal.target.header
        point = goal.target.point
        target = self._to_map((point.x, point.y, point.z), header)[0]
        furniture = None
        if goal.furniture.points:
            furniture = self._to_map([(q.x, q.y, q.z) for q in goal.furniture.points], header)
        tried = [self._to_map((pose.pose.position.x, pose.pose.position.y, 0.0), pose.header)[0]
                 for pose in goal.tried]
        costmap = node.grab_costmap()
        view = choose_viewpoint(
            target, node.robot_pose(p('map_frame')), node.footprint(), costmap, furniture, tried,
            p('viewpoint_min_distance'), p('viewpoint_max_distance'))
        result.pose_found = True
        self._fill_pose(result.pose, view)
        result.distance = view.distance
        self._prepare(progress, stop)
        self._forget_object()
        progress(f'Driving to a viewpoint {view.distance:.1f} m from the object')
        node.drive_to(view.x, view.y, view.yaw, stop=stop)
        return (f'The robot stands {view.distance:.1f} m from the assumed object position and '
                'faces it. The Kinect looks straight down, tilt it to about -45 deg to see the '
                'object')

    def locate_object(self, goal, result, progress, stop):
        node, pipeline = self.node, self.pipeline
        if not goal.prompt.strip():
            raise RosError('The prompt is empty')
        self._forget_object()
        result.tilt_deg = math.degrees(node.kinect_tilt())
        frame = node.kinect.wait_received_after(time.monotonic(), node.p('kinect_timeout_s'))
        if frame is None:
            raise RosError(f'No Kinect image on {node.p("kinect_image_topic")}')
        self._fill_image(result.image, frame, [])
        expected = None
        if goal.expected.header.frame_id:
            point = goal.expected.point
            expected = self._to_map((point.x, point.y, point.z), goal.expected.header)[0]
        view = f'The Kinect is tilted to {result.tilt_deg:.0f} deg'
        if result.tilt_deg < LOOKS_DOWN:
            view = 'The Kinect looks straight down, tilt it to about -45 deg first'

        def closest(detection):
            """Hit closest to the expected position, else with the best score; needs depth."""
            result.hits = len(detection.scores)
            to_map = node.lookup(node.p('map_frame'), detection.camera_frame, detection.stamp)
            distances = []
            for order, mask in enumerate(detection.masks):
                points = mask_to_points(mask, detection.depth_m, detection.K,
                                        detection.crop[:2])
                if len(points) == 0:
                    distances.append(math.inf)
                elif expected is None:
                    distances.append(order)  # sorted by score
                else:
                    position = transform_points(points, *to_map).mean(axis=0)
                    distances.append(math.dist(position[:2], expected[:2]))
            index = int(np.argmin(distances))
            if math.isinf(distances[index]):
                raise RosError(f'"{goal.prompt}" is in the image, but without a valid depth')
            return index

        height, width = frame.image.shape[:2]
        try:
            detection = pipeline.detect(frame.image, (0, 0, width, height), goal.prompt,
                                        progress, stop=stop, choose=closest)
        except RosError as error:
            pipeline.detection = None
            raise RosError(f'{error}. {view}') from error
        result.score = float(detection.scores[detection.selected])
        self._fill_image(result.image, frame, [detection.mask])
        box = cv2.boundingRect(np.ascontiguousarray(detection.mask, dtype=np.uint8))
        (result.region.x_offset, result.region.y_offset,
         result.region.width, result.region.height) = map(int, box)
        rotation, translation = node.base_in_map(detection.stamp)
        base_position = detection.points.mean(axis=0)
        position = rotation @ base_position + translation
        self._map_header(result.position.header)
        (result.position.point.x, result.position.point.y,
         result.position.point.z) = map(float, position)
        ahead, left = base_position[:2]
        text = (f'Found "{goal.prompt}" with score {result.score:.2f}, {result.hits} hit(s), '
                f'{math.hypot(ahead, left):.2f} m from the robot')
        if expected is not None:
            distance = math.dist(position[:2], expected[:2])
            text += f' and {distance:.2f} m from the expected position'
            if distance > FAR_FROM_EXPECTED:
                text += ', so it may be another object'
        stop.check()
        try:
            table = pipeline.find_table(progress)
        except (RosError, TableError) as error:
            return (f'{text}. But the table below it was not found, so docking is not possible '
                    f'from here: {skill_text(str(error))}. {view}')
        result.table_found = True
        return f'{text}. It stands on a surface {table.height:.2f} m high. {view}'

    def _fill_image(self, message, frame, masks):
        """JPEG of the Kinect image with outlined masks."""
        bgr = cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR)
        for mask in masks:
            size = 2 * OUTLINE_GAP + 1
            wider = cv2.dilate(np.ascontiguousarray(mask, dtype=np.uint8),
                               np.ones((size, size), np.uint8))
            contours, _ = cv2.findContours(
                wider, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(bgr, contours, -1, (0, 0, 255), 1)
        encoded, data = cv2.imencode(
            '.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, int(self.node.p('jpeg_quality'))])
        if encoded:
            message.header = frame.header
            message.format = 'jpeg'
            message.data = data.tobytes()

    def dock_at_object(self, goal, result, progress, stop):
        pipeline = self.pipeline
        dock = pipeline.find_dock_pose(progress)
        self._fill_pose(result.pose, dock)
        self._prepare(progress, stop)
        try:
            arrival = pipeline.drive_and_dock(progress, stop=stop)
        except RosError as error:
            again = '' if pipeline.dock is not None else \
                '. Use drive_to_viewpoint and locate_object again before the next try'
            raise RosError(f'{error}{again}') from error
        result.docked = dock.docked
        text = ('Docked at the table' if dock.docked else 'Standing with a gap at the table')
        text += (f': gap {arrival.gap * 100:.1f} cm, turned {math.degrees(arrival.turn):.1f} deg, '
                 f'the object is {arrival.ahead:.2f} m ahead and {abs(arrival.left):.2f} m to the '
                 f'{"left" if arrival.left > 0 else "right"}')
        if dock.rejected:
            text += '. Not used: ' + '; '.join(dock.rejected)
        return text

    def pick_object(self, goal, result, progress, stop):
        result.failed_stage = 'detect'
        result.claw_position = self.node.claw_position()
        if self._is_holding(result.claw_position):
            result.arm_folded = self._arm_folded()
            raise RosError('The claw already holds something, nothing was moved. Use open_claw '
                           'first')
        if not self.pipeline.arrived:
            result.arm_folded = self._arm_folded()
            raise RosError('The robot is not docked at the object, nothing was moved. Use '
                           'locate_object and dock_at_object first')
        try:
            self._pick(result, progress, stop)
        except StopRequested:
            result.arm_folded = self._arm_folded()
            raise
        except Exception as error:
            if not isinstance(error, (RosError, TableError)):
                self.node.get_logger().error(f'pick_object: {traceback.format_exc()}')
            recovery = self._recover(progress, stop)
            result.arm_folded = self._arm_folded()
            if not result.arm_folded:
                again = 'Use prepare_drive before anything else'
            elif result.failed_stage in ('detect', 'fold'):
                # The robot or the object is not where it was
                again = 'Use drive_to_viewpoint, locate_object and dock_at_object again'
            else:
                again = 'pick_object can be repeated from here'
            raise RosError(f'Failed at the stage {result.failed_stage}: {error}. {recovery}. '
                           f'{again}') from error
        result.failed_stage = ''
        result.arm_folded = True
        return (f'The claw holds something (position {self.node.claw_position():.2f} rad) and '
                'the arm is folded')

    def _pick(self, result, progress, stop):
        """The stages in order; result.failed_stage is always the current one."""
        pipeline = self.pipeline

        def pick_progress(text):
            for start, stage in PICK_STAGES.items():
                if text.startswith(start):
                    result.failed_stage = stage
            progress(text)

        self._fold(progress, stop)  # it hides the object otherwise, e.g. after a cancel
        pipeline.detect_again(progress, stop=stop)
        result.failed_stage = 'approach'
        grasp = pipeline.move_to_pregrasp_and_match(progress, stop=stop)
        if grasp.pick is None:
            raise RosError('No grasp found on the object: '
                           + (grasp.pick_error or 'nothing detected in the wrist image'))
        result.claw_position = float(pipeline.pick(pick_progress, stop=stop))
        if not self._is_holding(result.claw_position):
            result.failed_stage = 'grasp'
            raise RosError(f'The claw closed to {result.claw_position:.2f} rad, there is nothing '
                           'between the fingers')
        self._check_still_holding('lost while lifting')
        result.failed_stage = 'fold'
        self._fold(progress, stop)
        self._check_still_holding('lost while folding the arm, it may lie on the robot')

    def _check_still_holding(self, what):
        position = self.node.claw_position()
        if not self._is_holding(position):
            raise RosError(f'The object was {what}, the claw is at {position:.2f} rad now')

    def _recover(self, progress, stop):
        """Open the claw and fold the arm, both even if the other one fails."""
        outcomes = []
        for text, done, action in (
                ('Opening the claw', 'The claw is open',
                 lambda: self.pipeline.release(stop=stop)),
                ('Folding the arm', 'the arm is folded', lambda: self._fold(progress, stop))):
            progress(text)
            try:
                action()
                outcomes.append(done)
            except RosError as error:
                outcomes.append(f'{text} failed too: {error}')
        return ', '.join(outcomes)

    def _arm_folded(self):
        try:
            self.node.check_arm_folded()
        except RosError:
            return False
        return True

    def open_claw(self, goal, result, progress, stop):
        result.was_holding = self._is_holding()
        position = self.pipeline.release(progress, stop=stop)
        if self.node.p('claw_open') - position > self.node.p('claw_hold_open_margin'):
            raise RosError(f'The claw did not open, it is at {position:.2f} rad')
        return ('The claw is open, what it held has dropped' if result.was_holding else
                'The claw is open, it held nothing before')


class ActionInterface:
    """Serves the skills of a SkillServer as the actions /object_skills/<name>."""

    def __init__(self, node, skills):
        self.node = node
        self.skills = skills
        self._stops = {}  # {goal id: StopToken}
        group = ReentrantCallbackGroup()
        self.servers = [
            ActionServer(
                node, action, f'/object_skills/{name}',
                execute_callback=lambda handle, name=name, action=action: self._execute(
                    handle, name, action),
                handle_accepted_callback=self._accepted, cancel_callback=self._cancel,
                callback_group=group)
            for name, action in SKILLS.items()]

    def _accepted(self, handle):
        # Before a cancel can arrive
        self._stops[bytes(handle.goal_id.uuid)] = StopToken()
        handle.execute()

    def _cancel(self, handle):
        stop = self._stops.get(bytes(handle.goal_id.uuid))
        if stop is not None:
            stop.request()
        return CancelResponse.ACCEPT

    def _execute(self, handle, name, action):
        key = bytes(handle.goal_id.uuid)
        logger = self.node.get_logger()

        def progress(text):
            text = text.removesuffix(' ...')
            logger.info(f'{name}: {text}')
            handle.publish_feedback(action.Feedback(step=text))

        result, start = action.Result(), time.monotonic()
        try:
            outcome = self.skills.run(name, handle.request, result, progress, self._stops[key])
            logger.info(
                f'{name} {outcome} after {time.monotonic() - start:.1f} s: {result.message}')
            if outcome == SUCCEEDED:
                handle.succeed()
            elif outcome == CANCELED and handle.is_cancel_requested:
                handle.canceled()
            else:
                handle.abort()
        finally:
            del self._stops[key]
        return result

    def wait_until_sent(self, timeout=2.0):
        """Wait until the clients of all ended skills have their result."""
        deadline = time.monotonic() + timeout
        while self._stops and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(0.3)  # the executor sends a result after the callback has returned


def _spin(executor):
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


def main(args=None):
    # ROS must still work after a signal, to stop a motion
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    # No threading.Event: its set() can deadlock in a handler that interrupts its own wait()
    signals = []
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda number, _: signals.append(number))
    node = GraspNode()
    declare_skill_parameters(node)
    pipeline = GraspPipeline(node)
    pipeline.load_models(node.get_logger().info)
    skills = SkillServer(node, pipeline)
    interface = ActionInterface(node, skills)
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=_spin, args=(executor,), daemon=True)
    spin_thread.start()
    node.get_logger().info(f'Skills ready: {", ".join(SKILLS)}')
    while not signals:
        time.sleep(0.2)
    if not skills.shutdown():
        node.get_logger().error('Closed without a confirmed stop of the running motion')
    interface.wait_until_sent()
    # The spin thread has to be stopped explicitly
    rclpy.try_shutdown()
    spin_thread.join(timeout=2.0)


if __name__ == '__main__':
    main()
