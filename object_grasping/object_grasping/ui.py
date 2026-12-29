"""PyQt6 window: Kinect view with crop selection, detection overlay and the wrist result."""

import threading
import traceback

import cv2
import numpy as np
from PyQt6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen
from PyQt6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton,
    QSpinBox, QVBoxLayout, QWidget)

from object_grasping.grasp_detection import GRASP_MODELS
from object_grasping.ros_interface import StopRequested, StopToken
from object_grasping.table import BLOCKED, FREE, UNKNOWN, project_line

SELECTED_COLOR = np.array([0, 255, 0], dtype=np.float32)
OTHER_COLOR = np.array([0, 120, 255], dtype=np.float32)


def overlay_masks(image, masks, selected=None, offset=(0, 0), alpha=0.5):
    """Blend masks (in coordinates shifted by offset) into a copy of an RGB image."""
    out = image.astype(np.float32)
    x, y = offset
    for i, mask in enumerate(masks):
        h, w = mask.shape
        region = out[y:y + h, x:x + w]
        color = SELECTED_COLOR if i == selected else OTHER_COLOR
        a = alpha if i == selected else alpha * 0.5
        region[mask] = region[mask] * (1 - a) + color * a
    out = out.astype(np.uint8)
    for i, mask in enumerate(masks):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        color = (0, 255, 0) if i == selected else (0, 120, 255)
        cv2.drawContours(out, contours, -1, color, 2, offset=(x, y))
    return out


def draw_table(image, table, rotation, translation, K):
    """Draw the table into a copy of the color image taken from the given camera pose.

    Blue area: visible table; green: free edges, the closest one to the object thick; red: other
    edges. Returns (image, whether a part of the table lies outside of it).
    """
    out = image.copy()
    h, w = image.shape[:2]

    def lines(points, closed=False):
        # Fixed-point pixels, limited to what OpenCV can handle
        return [np.clip(line * 8, -2 ** 28, 2 ** 28).round().astype(np.int32)
                for line in project_line(points, rotation, translation, K, closed)]

    area = lines(table.polygon, closed=True)
    if area:
        cv2.fillPoly(out, area, (60, 140, 255), cv2.LINE_AA, 3)
        out = cv2.addWeighted(out, 0.3, image, 0.7, 0)
    nearest = table.nearest_edge
    for edge in sorted(table.edges, key=lambda edge: edge.kind == FREE):
        color = (0, 255, 0) if edge.kind == FREE else (255, 0, 0)
        cv2.polylines(out, lines([edge.start, edge.end]), False, color,
                      6 if edge is nearest else 2, cv2.LINE_AA, 3)
    corners = (table.polygon - translation) @ rotation
    uvw = corners @ np.asarray(K).T
    visible = (corners[:, 2] > 0) & (uvw[:, :2] >= 0).all(axis=1) & (
        uvw[:, :2] <= uvw[:, 2:] * (w - 1, h - 1)).all(axis=1)
    return out, not visible.all()


def draw_dock(image, dock, footprint, rotation, translation, K):
    """Draw the robot outline at the dock pose on the floor (z = 0) into a copy of the image:
    blue docked, orange with a gap to the edge. The camera pose is in the frame of the dock pose.
    Returns (image, whether the outline is visible)."""
    out = image.copy()
    h, w = image.shape[:2]
    color = (0, 200, 255) if dock.docked else (255, 160, 0)
    visible = False

    def project(ends):
        return project_line(np.column_stack((ends, (0.0, 0.0))), rotation, translation, K)

    for ends in dock.lines(footprint):
        for line in project(ends):
            visible |= bool(((line >= 0) & (line <= (w - 1, h - 1))).all(axis=1).any())
            pixels = np.clip(line * 8, -2 ** 28, 2 ** 28).round().astype(np.int32)
            cv2.polylines(out, [pixels], False, color, 3, cv2.LINE_AA, 3)
    label = 'dock' if dock.docked else f'gap {dock.gap:.2f} m'
    scale = h / 720
    for line in project(np.repeat(dock.place([(-0.116, 0.0)]), 2, axis=0)):
        u = int(np.clip(line[0, 0] - 60 * scale, 0, w - 190 * scale))
        v = int(np.clip(line[0, 1] + 45 * scale, 30 * scale, h - 15 * scale))
        for text_color, width in (((0, 0, 0), 5), (color, 2)):
            cv2.putText(out, label, (u, v),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, text_color, width, cv2.LINE_AA)
    return out, visible


def describe_dock(dock):
    text = 'Dock, front at the edge' if dock.docked else \
        f'Stand-off, {dock.gap:.3f} m gap to the edge'
    text += (f' | x {dock.x:.3f} y {dock.y:.3f} m, {np.degrees(dock.yaw):.1f} deg in the map | '
             f'object {dock.distance:.3f} m behind the edge')
    if abs(dock.left) > 0.005:
        text += f', {abs(dock.left):.3f} m to the {"left" if dock.left > 0 else "right"}'
    if dock.rejected:
        text += ' | not used: ' + '; '.join(dock.rejected)
    return text


def describe_arrival(dock, arrival):
    side = 'left' if arrival.left >= 0 else 'right'
    return (f'{"Docked" if dock.docked else "At the table"} | gap {arrival.gap:.3f} m, turned '
            f'{np.degrees(arrival.turn):.1f} deg | object {arrival.ahead:.3f} m in front, '
            f'{abs(arrival.left):.3f} m to the {side}')


def describe_first_pose(result):
    x, y, z = result.plan.first_xyz
    text = (f'At the first stereo pose | tool0 at ({x:.3f}, {y:.3f}, {z:.3f}) m, '
            f'{result.error * 1000:.1f} mm from the target, {result.height:.3f} m above the object')
    if result.plan.flipped:
        text += ' | elbow flipped'
    return f'{text} | WARNING: {result.note}' if result.note else text


def draw_window(image, window):
    """Frame of the crop (x, y, w, h) of Detect again in a copy of the image."""
    x, y, w, h = window
    return cv2.rectangle(image.copy(), (x, y), (x + w - 1, y + h - 1), (0, 200, 255),
                         max(2, image.shape[0] // 200))


def describe_table(table):
    longer, shorter = table.extent
    text = f'Table {table.height:.3f} m high, {longer:.2f} x {shorter:.2f} m visible | '
    nearest = table.nearest_edge
    if nearest is None:
        text += 'NO FREE EDGE'
    else:
        text += f'object {nearest.distance(table.object_position):.3f} m from the free edge'
    count = {kind: sum(edge.kind == kind for edge in table.edges)
             for kind in (FREE, BLOCKED, UNKNOWN)}
    return (f'{text} | edges: {count[FREE]} free, {count[BLOCKED]} at a wall or object, '
            f'{count[UNKNOWN]} not fully seen')


def draw_grasp(image, grasp):
    """Draw the GraspCNN input crop and the grasp rectangle into a copy of an RGB image.

    The jaw sides of the rectangle are red, the sides along the opening direction blue.
    """
    out = image.copy()
    x, y, w, h = grasp.crop
    cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), (255, 220, 0), 1)
    corners = np.round(grasp.corners).astype(np.int32)
    for i, color in enumerate(((0, 120, 255), (255, 0, 0), (0, 120, 255), (255, 0, 0))):
        cv2.line(out, tuple(corners[i]), tuple(corners[(i + 1) % 4]), color, 2, cv2.LINE_AA)
    center = tuple(int(round(v)) for v in grasp.center)
    cv2.circle(out, center, 4, (255, 0, 0), -1, cv2.LINE_AA)
    return out


def draw_shape_result(shape_result):
    """Render a ShapeGraspResult as RGB: shape image with contours and candidates drawn.

    Pixels inside the (morphologically closed) contour mask that received no
    stereo point are filled by inpainting the neighbouring heights, so a
    sparse cloud on a small object displays as a solid silhouette instead of
    a grid of empty lines. This only affects the display: the shape image,
    the cloud and all grasp geometry keep using the real points. Outer
    contours are green, inner contours (holes) orange, all candidates grey,
    and the selected candidate like contour_line_example.png: source segment red,
    virtual line green, centre yellow.
    """
    shape = shape_result.shape
    gray = np.asarray(shape.image)
    contour_mask = getattr(shape_result, 'contour_mask', None)
    if contour_mask is not None:
        missing = np.asarray(contour_mask, dtype=bool) & ~np.asarray(shape.mask, dtype=bool)
        if missing.any():
            gray = cv2.inpaint(gray, missing.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    for polygon in shape_result.polygons:
        points = np.round(polygon.points).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [points], True, (0, 255, 0) if polygon.is_outer else (255, 140, 0), 1,
                      cv2.LINE_AA)
    for candidate in shape_result.candidates:
        ends = np.round(candidate.virtual_px).astype(int)
        cv2.line(out, tuple(ends[0]), tuple(ends[1]), (120, 120, 120), 1, cv2.LINE_AA)
        centre = tuple(int(round(v)) for v in candidate.center_px)
        cv2.circle(out, centre, 2, (120, 120, 120), -1, cv2.LINE_AA)
    if shape_result.mass_center_px is not None:
        centre = tuple(int(round(v)) for v in shape_result.mass_center_px)
        cv2.drawMarker(out, centre, (0, 200, 255), cv2.MARKER_CROSS, 8, 1, cv2.LINE_AA)
    selected = shape_result.selected
    if selected is not None:
        source = np.round(selected.source_px).astype(int)
        ends = np.round(selected.virtual_px).astype(int)
        cv2.line(out, tuple(source[0]), tuple(source[1]), (255, 0, 0), 2, cv2.LINE_AA)
        cv2.line(out, tuple(ends[0]), tuple(ends[1]), (0, 255, 0), 2, cv2.LINE_AA)
        centre = tuple(int(round(v)) for v in selected.center_px)
        cv2.circle(out, centre, 4, (255, 255, 0), -1, cv2.LINE_AA)
    return out


class ImageView(QWidget):
    """Shows an RGB image scaled to fit. Mouse drag selects a crop, a click reports a pixel."""

    crop_selected = pyqtSignal(tuple)  # (x, y, w, h) in image pixels
    clicked = pyqtSignal(int, int)  # image pixel

    def __init__(self, selectable=True):
        super().__init__()
        self.setMinimumSize(320, 240)
        self._image = None
        self._qimage = None
        self.crop = None
        self._drag_start = None
        self._drag_end = None
        self.selectable = selectable
        self.text = ''

    def set_image(self, image):
        self._image = np.ascontiguousarray(image)
        h, w = self._image.shape[:2]
        self._qimage = QImage(self._image.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        self.update()

    def image_size(self):
        return None if self._image is None else self._image.shape[1::-1]

    def _target_rect(self):
        w, h = self.image_size()
        scale = min(self.width() / w, self.height() / h)
        tw, th = w * scale, h * scale
        return QRectF((self.width() - tw) / 2, (self.height() - th) / 2, tw, th), scale

    def _to_image(self, pos):
        rect, scale = self._target_rect()
        w, h = self.image_size()
        x = int(np.clip((pos.x() - rect.x()) / scale, 0, w - 1))
        y = int(np.clip((pos.y() - rect.y()) / scale, 0, h - 1))
        return x, y

    def _to_widget(self, x, y):
        rect, scale = self._target_rect()
        return QPointF(rect.x() + x * scale, rect.y() + y * scale)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(30, 30, 30))
        if self._qimage is None:
            painter.setPen(QColor(200, 200, 200))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.text or 'No image')
            return
        rect, _ = self._target_rect()
        painter.drawImage(rect, self._qimage)
        crop = self._drag_crop() or self.crop
        if crop is not None:
            x, y, w, h = crop
            painter.setPen(QPen(QColor(255, 220, 0), 2, Qt.PenStyle.DashLine))
            painter.drawRect(QRectF(self._to_widget(x, y), self._to_widget(x + w, y + h)))
        if self.text:
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(rect.adjusted(6, 4, -6, -4),
                             Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, self.text)

    def _drag_crop(self):
        if self._drag_start is None or self._drag_end is None:
            return None
        (x0, y0), (x1, y1) = self._drag_start, self._drag_end
        x, y = min(x0, x1), min(y0, y1)
        return (x, y, abs(x1 - x0) + 1, abs(y1 - y0) + 1)

    def mousePressEvent(self, event):
        if self._image is None or event.button() != Qt.MouseButton.LeftButton:
            return
        self._drag_start = self._to_image(event.position())
        self._drag_end = None

    def mouseMoveEvent(self, event):
        if self._drag_start is not None and self.selectable:
            self._drag_end = self._to_image(event.position())
            self.update()

    def mouseReleaseEvent(self, event):
        if self._drag_start is None:
            return
        crop = self._drag_crop()
        start = self._drag_start
        self._drag_start = self._drag_end = None
        if crop is not None and crop[2] > 8 and crop[3] > 8:
            self.crop = crop
            self.crop_selected.emit(crop)
        else:
            self.clicked.emit(*start)
        self.update()


class Worker(QObject):
    """Runs one blocking job at a time in a background thread and reports through signals."""

    progress = pyqtSignal(str)
    stage = pyqtSignal(str, object)
    finished = pyqtSignal(str, object)  # job name, result
    failed = pyqtSignal(str, str)  # job name, error text
    stopped = pyqtSignal(str)
    _done = pyqtSignal(str, object, object)

    def __init__(self):
        super().__init__()
        self.busy = False
        self.stopping = False
        self._stop = None
        self._thread = None
        self._done.connect(self._complete)

    def request_stop(self):
        if self._stop is None or self.stopping:
            return False
        self._stop.request()
        self.stopping = True
        return True

    def run(self, name, function, *args, stoppable=False, **kwargs):
        if self.busy:
            self.progress.emit('Busy, please wait ...')
            return False

        self.busy = True
        if stoppable:
            self._stop = StopToken()
            kwargs['stop'] = self._stop

        def job():
            try:
                result = function(*args, progress=self.progress.emit, **kwargs)
            except StopRequested as error:
                self._done.emit(name, None, error)
            except Exception as error:  # report every failure in the UI
                traceback.print_exc()
                self._done.emit(name, None, error)
            else:
                self._done.emit(name, result, None)

        self._thread = threading.Thread(target=job, daemon=True)
        self._thread.start()
        return True

    def shutdown(self, timeout=9.0):
        """Stop a running motion before the program ends; returns False if unconfirmed."""
        if self._stop is None:
            return True
        self._stop.request()
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _complete(self, name, result, error):
        self.busy = self.stopping = False
        self._stop = None
        if isinstance(error, StopRequested):
            self.stopped.emit(str(error))
        elif error is not None:
            self.failed.emit(name, str(error) or type(error).__name__)
        else:
            self.finished.emit(name, result)


class MainWindow(QMainWindow):
    def __init__(self, node, pipeline):
        super().__init__()
        self.node = node
        self.pipeline = pipeline
        self.setWindowTitle('ARIPS object grasping')
        self.frozen = False
        self.wrist_frozen = False
        self._kinect_seq = -1
        self._wrist_seq = -1

        self.kinect_view = ImageView()
        self.kinect_view.text = 'Waiting for Kinect image ...'
        self.wrist_view = ImageView(selectable=False)
        self.wrist_view.text = 'Waiting for wrist image ...'
        self.shape_view = ImageView(selectable=False)
        self.shape_view.text = 'No shape image yet'
        self.prompt = QLineEdit()
        self.prompt.setPlaceholderText('Object prompt, e.g. "orange cube"')
        self.search_button = QPushButton('Search view')
        self.search_button.setToolTip(
            'Tilt the Kinect down by 45 degrees to find objects on tables, then show live images')
        self.detect_button = QPushButton('Detect')
        self.detect_and_pick_button = QPushButton('Detect and pick')
        self.detect_and_pick_button.setToolTip(
            'Detect in the latest Kinect image, then move the arm to pick the object')
        self.move_button = QPushButton('Move to pre-grasp')
        self.move_button.setEnabled(False)
        self.pick_button = QPushButton('Pick')
        self.pick_button.setEnabled(False)
        self.release_button = QPushButton('Release')
        self.release_button.setToolTip('Open the claw')
        self.reset_button = QPushButton('Reset arm')
        self.stop_button = QPushButton('Stop')
        self.stop_button.setEnabled(False)
        self.stop_button.setToolTip('Cancel the current grasp UI operation and its motion')
        self.live_button = QPushButton('Live view')
        self.grasp_model = QComboBox()
        for name, label in GRASP_MODELS.items():
            self.grasp_model.addItem(label, name)
        self.grasp_model.setCurrentIndex(max(0, self.grasp_model.findData(pipeline.grasp_model)))
        self.grasp_model.setToolTip('Grasp detection model for the wrist image')
        self.contour_epsilon = QDoubleSpinBox()
        self.contour_epsilon.setRange(0.001, 0.05)
        self.contour_epsilon.setSingleStep(0.001)
        self.contour_epsilon.setDecimals(3)
        try:
            epsilon = float(getattr(pipeline, 'shape_contour_epsilon', 0.02))
        except (TypeError, ValueError):
            epsilon = 0.02
        self.contour_epsilon.setValue(min(0.05, max(0.001, epsilon)))
        self.contour_epsilon.setToolTip(
            'Shape contour precision: approxPolyDP epsilon as a fraction of the contour '
            'perimeter (larger = coarser polygon)')
        self.pixel_threshold = QSpinBox()
        self.pixel_threshold.setRange(0, 255)
        self.pixel_threshold.setSingleStep(5)
        try:
            threshold = int(getattr(pipeline, 'shape_pixel_threshold', 128))
        except (TypeError, ValueError):
            threshold = 128
        self.pixel_threshold.setValue(min(255, max(0, threshold)))
        self.pixel_threshold.setToolTip(
            'Shape-image pixel threshold: pixels with a value below this are ignored '
            'when extracting the contour. 255 is the top of the object, 0 is 3 cm below it '
            '(shape_height_range), so 128 keeps the upper 1.5 cm')
        self.center_weight = QDoubleSpinBox()
        self.center_weight.setRange(0.0, 100.0)
        self.center_weight.setSingleStep(0.1)
        self.center_weight.setDecimals(2)
        self.center_weight.setKeyboardTracking(False)
        self.center_weight.setValue(getattr(pipeline, 'shape_center_weight', 1.0))
        self.center_weight.setToolTip(
            'Score points per millimetre from the shape mass centre (0 ignores distance)')
        self.joint_weight = QDoubleSpinBox()
        self.joint_weight.setRange(0.0, 5.0)
        self.joint_weight.setSingleStep(0.05)
        self.joint_weight.setDecimals(2)
        try:
            joint_weight = float(getattr(pipeline, 'shape_joint_weight', 0.25))
        except (TypeError, ValueError):
            joint_weight = 0.25
        self.joint_weight.setValue(min(5.0, max(0.0, joint_weight)))
        self.joint_weight.setToolTip(
            'Joint movement cost: score points per degree of summed revolute-joint '
            'movement from the current arm position to a grasp candidate')
        self.table_button = QPushButton('1 Find table')
        self.table_button.setToolTip('Find the table below the detected object and its edges')
        self.dock_button = QPushButton('2 Dock pose')
        self.dock_button.setToolTip('Choose the robot pose at the table edge. Needs the '
                                    'navigation for its costmap; nothing moves')
        self.drive_button = QPushButton('3 Drive and dock')
        self.drive_button.setToolTip('Tilt the Kinect straight down and drive to the dock pose. '
                                     'THE ROBOT MOVES; Stop cancels the drive')
        self.again_button = QPushButton('4 Detect again')
        self.again_button.setToolTip('At the table: tilt the Kinect straight down and find the '
                                     'object again around its stored position')
        self.stereo_button = QPushButton('5 First stereo pose')
        self.stereo_button.setToolTip('Move the arm to the first stereo pose above the object, '
                                      'as Move to pre-grasp does first. THE ARM MOVES')
        self._disable_table_steps()
        self.status = QLabel('Loading grasp model ...')
        self.status.setWordWrap(True)
        # Room for two lines, so that the buttons (Stop!) do not move with the text
        self.status.setMinimumHeight(2 * self.status.fontMetrics().lineSpacing())
        self.status.setAlignment(Qt.AlignmentFlag.AlignTop)

        views = QHBoxLayout()
        views.addWidget(self.kinect_view, 3)
        views.addWidget(self.wrist_view, 2)
        views.addWidget(self.shape_view, 2)
        controls = QHBoxLayout()
        controls.addWidget(QLabel('Prompt:'))
        controls.addWidget(self.prompt, 1)
        for button in (self.search_button, self.detect_button, self.detect_and_pick_button,
                       self.move_button, self.pick_button,
                       self.release_button, self.reset_button,
                       self.stop_button, self.live_button):
            controls.addWidget(button)
        controls.addWidget(QLabel('Grasp model:'))
        controls.addWidget(self.grasp_model)
        steps = QHBoxLayout()
        steps.addWidget(QLabel('Object on a table:'))
        steps.addWidget(self.table_button)
        steps.addWidget(self.dock_button)
        steps.addWidget(self.drive_button)
        steps.addWidget(self.again_button)
        steps.addWidget(self.stereo_button)
        steps.addStretch(1)
        shape_controls = QHBoxLayout()
        shape_controls.addWidget(QLabel('Contour eps:'))
        shape_controls.addWidget(self.contour_epsilon)
        shape_controls.addWidget(QLabel('Pixel threshold:'))
        shape_controls.addWidget(self.pixel_threshold)
        shape_controls.addWidget(QLabel('Centre cost/mm:'))
        shape_controls.addWidget(self.center_weight)
        shape_controls.addWidget(QLabel('Joint cost/deg:'))
        shape_controls.addWidget(self.joint_weight)
        shape_controls.addStretch(1)
        layout = QVBoxLayout()
        layout.addLayout(views, 1)
        layout.addLayout(controls)
        layout.addLayout(steps)
        layout.addLayout(shape_controls)
        layout.addWidget(self.status)
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)
        self.resize(1700, 650)

        self.worker = Worker()
        self.worker.progress.connect(self._on_progress)
        self.worker.stage.connect(self._on_stage)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.stopped.connect(self._on_stopped)

        self.search_button.clicked.connect(self._search_view)
        self.detect_button.clicked.connect(self._detect)
        self.detect_and_pick_button.clicked.connect(self._detect_and_pick)
        self.prompt.returnPressed.connect(self._detect)
        self.table_button.clicked.connect(self._find_table)
        self.dock_button.clicked.connect(self._find_dock_pose)
        self.drive_button.clicked.connect(self._drive_and_dock)
        self.again_button.clicked.connect(self._detect_again)
        self.stereo_button.clicked.connect(self._first_stereo_pose)
        self.move_button.clicked.connect(self._move)
        self.pick_button.clicked.connect(self._pick)
        self.release_button.clicked.connect(self._release)
        self.reset_button.clicked.connect(self._reset)
        self.stop_button.clicked.connect(self._stop)
        self.live_button.clicked.connect(self._live)
        self.grasp_model.currentIndexChanged.connect(self._on_grasp_model)
        self.contour_epsilon.valueChanged.connect(self._on_contour_epsilon)
        self.pixel_threshold.valueChanged.connect(self._on_pixel_threshold)
        self.center_weight.valueChanged.connect(self._on_center_weight)
        self.joint_weight.valueChanged.connect(self._on_joint_weight)
        self.kinect_view.crop_selected.connect(self._on_crop)
        self.kinect_view.clicked.connect(self._on_click)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh)
        self.timer.start(50)
        self.worker.run('load', pipeline.load_models)

    # ---- live images --------------------------------------------------------------------

    def _refresh(self):
        if not self.frozen and self.node.kinect.seq != self._kinect_seq:
            self._kinect_seq = self.node.kinect.seq
            frame = self._safe_latest(self.node.kinect)
            if frame is not None:
                self.kinect_view.text = ''
                self.kinect_view.set_image(frame.image)
        if not self.wrist_frozen and self.node.wrist.seq != self._wrist_seq:
            self._wrist_seq = self.node.wrist.seq
            frame = self._safe_latest(self.node.wrist)
            if frame is not None:
                self.wrist_view.text = 'live'
                self.wrist_view.set_image(frame.image)

    def _safe_latest(self, source):
        try:
            return source.latest()
        except Exception as error:
            self._on_progress(str(error))
            return None

    def _show_live_images(self):
        self.frozen = False
        self.wrist_frozen = False
        self._disable_table_steps()
        self.move_button.setEnabled(False)
        self.pick_button.setEnabled(False)
        self._kinect_seq = self._wrist_seq = -1

    def _live(self):
        self._show_live_images()
        if self._arrived:
            self._enable_arm_steps()
        else:
            self.pipeline.clear_table()
        self._on_progress('Live view')

    # ---- actions ------------------------------------------------------------------------

    def _on_crop(self, crop):
        x, y, w, h = crop
        self._on_progress(f'Crop x={x} y={y} {w}x{h}')

    def _on_progress(self, text):
        if not self.worker.stopping:
            self.status.setText(text)

    def _current_crop(self, image):
        h, w = image.shape[:2]
        if self.kinect_view.crop is None:
            return (0, 0, w, h)
        x, y, cw, ch = self.kinect_view.crop
        return (x, y, min(cw, w - x), min(ch, h - y))

    def _search_view(self):
        if self._run_motion('search view', self.pipeline.search_view):
            self._live()

    def _detect(self):
        self._start_detection(automatic=False)

    def _detect_and_pick(self):
        self._start_detection(automatic=True)

    def _start_detection(self, automatic):
        prompt = self.prompt.text().strip()
        if not prompt:
            self._on_progress('Enter an object prompt first')
            return
        if self.worker.busy:
            self._on_progress('Busy, please wait ...')
            return
        if not automatic and self.frozen and self.pipeline.detection is not None:
            image = self.pipeline.detection.image
        else:
            frame = self._safe_latest(self.node.kinect)
            if frame is None:
                self.status.setText('No Kinect image yet')
                return
            image = frame.image
        self.frozen = True
        self._disable_table_steps()
        self.move_button.setEnabled(False)
        self.pick_button.setEnabled(False)
        self.kinect_view.set_image(image)
        crop = self._current_crop(image)
        if automatic:
            self.wrist_frozen = False
            self._wrist_seq = -1
            if self._run_motion('detect_and_pick', self.pipeline.detect_and_pick,
                                image, crop, prompt, stage=self.worker.stage.emit):
                self.detect_and_pick_button.setEnabled(False)
        else:
            self.worker.run('detect', self.pipeline.detect, image, crop, prompt)

    def _on_click(self, x, y):
        detection = self.pipeline.detection
        if not self.frozen or detection is None or self.worker.busy:
            return
        cx, cy, cw, ch = detection.crop
        if not (cx <= x < cx + cw and cy <= y < cy + ch):
            return
        hits = [i for i, m in enumerate(detection.masks) if m[y - cy, x - cx]]
        if hits and hits[0] != detection.selected:
            self._disable_table_steps()
            self.move_button.setEnabled(False)
            self.pick_button.setEnabled(False)
            self.worker.run('select', lambda progress: self.pipeline.select(hits[0]))

    def _disable_table_steps(self):
        self.table_button.setEnabled(False)
        self.dock_button.setEnabled(False)
        self.drive_button.setEnabled(False)
        self.again_button.setEnabled(False)
        self.stereo_button.setEnabled(False)

    @property
    def _arrived(self):
        return getattr(self.pipeline, 'arrived', False)

    def _enable_arm_steps(self, detected=False):
        self.again_button.setEnabled(self._arrived)
        self.stereo_button.setEnabled(self._arrived and detected)

    def _find_table(self):
        if self.worker.run('find table', self.pipeline.find_table):
            self._disable_table_steps()

    def _find_dock_pose(self):
        if self.worker.run('dock pose', self.pipeline.find_dock_pose):
            self._disable_table_steps()

    def _drive_and_dock(self):
        if self._run_motion('drive', self.pipeline.drive_and_dock):
            self._show_live_images()

    def _detect_again(self):
        if self._run_motion('detect again', self.pipeline.detect_again,
                            stage=self.worker.stage.emit):
            self._show_live_images()

    def _first_stereo_pose(self):
        if self._run_motion('first stereo pose', self.pipeline.move_to_first_stereo_pose):
            self._disable_table_steps()
            self.move_button.setEnabled(False)
            self.pick_button.setEnabled(False)

    def _move(self):
        if self._run_motion('move', self.pipeline.move_to_pregrasp_and_match,
                            stage=self.worker.stage.emit):
            self.move_button.setEnabled(False)
            self.pick_button.setEnabled(False)

    def _pick(self):
        if self._run_motion('pick', self.pipeline.pick):
            self.move_button.setEnabled(False)
            self.pick_button.setEnabled(False)

    def _release(self):
        self._run_motion('release', self.pipeline.release)

    def _reset(self):
        if self._run_motion('reset', self.pipeline.reset_arm):
            self.pick_button.setEnabled(False)

    def _run_motion(self, name, function, *args, **kwargs):
        if self.worker.run(name, function, *args, stoppable=True, **kwargs):
            self.stop_button.setEnabled(True)
            return True
        return False

    def _stop(self):
        if self.worker.request_stop():
            self.stop_button.setEnabled(False)
            self.status.setText('Stopping ...')

    def _clear_shape_view(self, text='Shape detection not selected'):
        self.shape_view._image = None
        self.shape_view._qimage = None
        self.shape_view.text = text
        self.shape_view.update()

    def _on_shape_tuning(self, widget, attribute, value):
        """Store a shape tuning value and recompute (and republish) the grasp in place."""
        if self.worker.busy:
            widget.blockSignals(True)
            try:
                widget.setValue(getattr(self.pipeline, attribute, value))
            except Exception:
                pass
            widget.blockSignals(False)
            self._on_progress('Busy, please wait ...')
            return
        try:
            setattr(self.pipeline, attribute, type(value)(value))
        except Exception:
            pass
        is_shape = getattr(self.pipeline, 'grasp_model', None) == 'shape_contours'
        if is_shape and self.wrist_frozen and getattr(self.pipeline, 'wrist', None) is not None:
            # detect_grasp recomputes the pick pose and publishes it on
            # /object_grasping/pick_pose, without any arm motion.
            self.pick_button.setEnabled(False)
            self.worker.run('grasp', self.pipeline.detect_grasp)

    def _on_contour_epsilon(self, value):
        self._on_shape_tuning(self.contour_epsilon, 'shape_contour_epsilon', float(value))

    def _on_pixel_threshold(self, value):
        self._on_shape_tuning(self.pixel_threshold, 'shape_pixel_threshold', int(value))

    def _on_center_weight(self, value):
        self._on_shape_tuning(self.center_weight, 'shape_center_weight', value)

    def _on_joint_weight(self, value):
        self._on_shape_tuning(self.joint_weight, 'shape_joint_weight', float(value))

    def _on_grasp_model(self):
        if self.worker.busy:
            self.grasp_model.setCurrentIndex(self.grasp_model.findData(self.pipeline.grasp_model))
            self._on_progress('Busy, please wait ...')
            return
        self.pipeline.grasp_model = self.grasp_model.currentData()
        if self.wrist_frozen and self.pipeline.wrist is not None:
            self.worker.run('grasp', self.pipeline.detect_grasp)

    # ---- results ------------------------------------------------------------------------

    def _show_detection(self, detection):
        image = overlay_masks(detection.image, detection.masks, detection.selected,
                              offset=detection.crop[:2])
        offset = getattr(detection, 'offset', None)
        if offset is not None:
            image = draw_window(image, detection.crop)
        self.kinect_view.set_image(image)
        text = f'{len(detection.masks)} instance(s), selected score ' \
               f'{detection.scores[detection.selected]:.2f}'
        if offset is not None:
            text += (f' | {np.linalg.norm(offset):.3f} m from the stored position '
                     f'({offset[0]:+.3f} ahead, {offset[1]:+.3f} left, {offset[2]:+.3f} up)')
        targets = detection.targets
        if targets is not None:
            pre, pg = targets.preliminary, targets.pre_grasp
            text += (f' | preliminary ({pre[0]:.3f}, {pre[1]:.3f}, {pre[2]:.3f}) m, '
                     f'pre-grasp ({pg[0]:.3f}, {pg[1]:.3f}, {pg[2]:.3f}) m '
                     f'from {targets.num_points} points')
            if getattr(targets, 'height_lowered', False):
                requested = getattr(targets, 'pre_grasp_requested', None)
                requested_z = '' if requested is None else f' from {requested[2]:.3f} m'
                text += (f' | WARNING: pre-grasp lowered{requested_z} to {pg[2]:.3f} m - '
                         f'the requested pose could not be reached only because of its '
                         f'height (joint_slider limit)')
        if len(detection.masks) > 1 and not self.worker.busy:
            text += ' | click another mask to select it'
        self._on_progress(text)

    def _draw_table(self):
        """Show the table in the detection image; returns (image, parts are outside of it)."""
        detection, table = self.pipeline.detection, self.pipeline.table
        image = overlay_masks(detection.image, detection.masks, detection.selected,
                              offset=detection.crop[:2])
        image, outside = draw_table(image, table, *detection.camera_pose, detection.K)
        self.kinect_view.set_image(image)
        return image, outside

    def _show_table(self, table):
        _, outside = self._draw_table()
        hint = ' | parts of the table are outside this image' if outside else ''
        self._on_progress(describe_table(table) + hint)

    def _show_dock(self, dock):
        image, _ = self._draw_table()
        detection = self.pipeline.detection
        rotation, translation = self.pipeline.map_pose
        camera_rotation, camera_translation = detection.camera_pose
        image, visible = draw_dock(
            image, dock, self.node.footprint(), rotation @ camera_rotation,
            rotation @ camera_translation + translation, detection.K)
        self.kinect_view.set_image(image)
        hint = '' if visible else ' | the pose is outside this image'
        self._on_progress(describe_dock(dock) + hint)

    def _show_wrist(self, result, correspondence_only=False):
        correspondence, grasp, pick = result.correspondence, result.grasp, result.pick
        shape_result = getattr(result, 'shape_result', None)
        self.wrist_frozen = True
        self.wrist_view.text = (f'frozen | mask {int(correspondence.mask.sum())} px, '
                                f'visibility {correspondence.visibility:.2f}')
        image = overlay_masks(result.image, [correspondence.mask], 0)
        if correspondence_only:
            self._on_progress('Object matched in the wrist image')
        elif shape_result is not None:
            self.shape_view.set_image(draw_shape_result(shape_result))
            selected = shape_result.selected
            if selected is None:
                self.shape_view.text = (
                    f'{len(shape_result.candidates)} candidates, '
                    f'{shape_result.rejected_long} too wide | no grasp selected')
                self._on_progress(
                    f'At pre-grasp; shape contours: no grasp candidate | {result.pick_error}')
            else:
                parts = selected.score_parts
                self.shape_view.text = (
                    f'{len(shape_result.candidates)} candidates | thr '
                    f'{getattr(shape_result, "threshold", 128)} | score '
                    f'{selected.score:.1f} (angle {parts["angle"]:.0f}, centre '
                    f'{parts["center"]:.0f}, length {parts["length"]:.0f}, joint '
                    f'{parts.get("joint", 0.0):.0f} '
                    f'[{parts.get("joint_deg", 0.0):.0f} deg]) | opening '
                    f'{selected.opening * 1000:.0f} mm')
                if pick is None:
                    pick_text = f'no pick pose: {result.pick_error}'
                else:
                    x, y, z = pick.position
                    self.wrist_view.text += f' | pick ({x:.3f}, {y:.3f}, {z:.3f}) m'
                    pick_text = (f'pick pose ({x:.3f}, {y:.3f}, {z:.3f}) m, yaw '
                                 f'{np.degrees(pick.yaw):.0f} deg from '
                                 f'{pick.num_points} points')
                self._on_progress(
                    f'At pre-grasp; Shape contours (tool0): grasp at tool0 '
                    f'({selected.center_tool[0]:.3f}, {selected.center_tool[1]:.3f}) m, '
                    f'opening {selected.opening * 1000:.0f} mm, '
                    f'score {selected.score:.1f} | {pick_text}')
            self.shape_view.update()
        elif grasp is None:
            self._clear_shape_view()
            self._on_progress('At pre-grasp; object matched in the wrist image, '
                              'but no grasp was detected')
        else:
            self._clear_shape_view()
            image = draw_grasp(image, grasp)
            cx, cy = grasp.center
            warning = '' if grasp.on_mask else ' | WARNING: grasp center is off the object'
            if pick is None:
                pick_text = f'no pick pose: {result.pick_error}'
            else:
                x, y, z = pick.position
                self.wrist_view.text += f' | pick ({x:.3f}, {y:.3f}, {z:.3f}) m'
                source = 'points' if pick.near_center else \
                    'object points (none near the grasp center)'
                pick_text = (f'pick pose ({x:.3f}, {y:.3f}, {z:.3f}) m, yaw '
                             f'{np.degrees(pick.yaw):.0f} deg from {pick.num_points} {source}')
            self._on_progress(
                f'At pre-grasp; {self.grasp_model.currentText()}: grasp at '
                f'({cx:.0f}, {cy:.0f}) px, angle {np.degrees(grasp.angle):.0f} deg, '
                f'opening {grasp.opening:.0f} px, jaw {grasp.jaw:.0f} px, '
                f'score {grasp.score:.2f}{warning} | {pick_text}')
        self.wrist_view.set_image(image)
        note = getattr(result, 'pregrasp_note', '') or \
            getattr(self.pipeline, 'pregrasp_note', '')
        if note and not correspondence_only:
            self.wrist_view.text += f' | {note}'
            self.status.setText(f'{self.status.text()} | WARNING: {note}')
            self.wrist_view.update()

    def _on_stage(self, name, result):
        if name == 'detection':
            self.frozen = True
            self._show_detection(result)
        elif name == 'window':
            self.frozen = True
            self.kinect_view.set_image(draw_window(*result))
        elif name == 'correspondence':
            self._show_wrist(result, correspondence_only=True)
        elif name == 'grasp':
            self._show_wrist(result)

    def _on_finished(self, name, result):
        self.stop_button.setEnabled(False)
        if name in ('detect', 'select', 'detect again'):
            self._show_detection(result)
            self.move_button.setEnabled(result.targets is not None)
            self.table_button.setEnabled(result.targets is not None and not self._arrived)
            self._enable_arm_steps(detected=result.targets is not None)
        elif name == 'find table':
            self._show_table(result)
            self.table_button.setEnabled(True)
            self.dock_button.setEnabled(True)
        elif name == 'dock pose':
            self._show_dock(result)
            self.table_button.setEnabled(True)
            self.dock_button.setEnabled(True)
            self.drive_button.setEnabled(True)
        elif name == 'drive':
            self._on_progress(describe_arrival(self.pipeline.dock, result))
            self._enable_arm_steps()
        elif name == 'first stereo pose':
            self._on_progress(describe_first_pose(result))
            self.move_button.setEnabled(True)
            self._enable_arm_steps(detected=True)
        elif name in ('move', 'grasp'):
            self._show_wrist(result)
            self.move_button.setEnabled(True)
            self.pick_button.setEnabled(result.pick is not None)
        elif name in ('pick', 'detect_and_pick'):
            self.detect_and_pick_button.setEnabled(True)
            self.move_button.setEnabled(True)
            self.status.setText(f'Picked and lifted; claw closed at {result:.2f}')
        elif name == 'release':
            self.status.setText(f'Claw opened to {result:.2f}')
        elif name == 'reset':
            self._live()
            self.status.setText('Arm at reset pose | Live view')
        elif name == 'search view':
            self.status.setText(f'Kinect tilted to {np.degrees(result):.0f} deg | Live view')
        elif name == 'load':
            self.status.setText('Ready. Drag a crop in the Kinect image, '
                                'enter a prompt and press Detect.')

    def _on_failed(self, name, error):
        self.stop_button.setEnabled(False)
        detection = self.pipeline.detection
        if name == 'detect_and_pick':
            if self.frozen and detection is not None:
                self._show_detection(detection)
                self.move_button.setEnabled(detection.targets is not None)
            self.detect_and_pick_button.setEnabled(True)
            self.status.setText(f'Detect and pick failed: {error}')
            return
        self.status.setText(f'{name} failed: {error}')
        if name in ('detect', 'select') and detection is not None:
            self._show_detection(detection)
            self.move_button.setEnabled(detection.targets is not None)
            self._enable_arm_steps(detected=detection.targets is not None)
            self.status.setText(f'{name} failed: {error}')
        elif name == 'detect again':
            self._enable_arm_steps()
        elif name == 'first stereo pose':
            self.move_button.setEnabled(True)
            self._enable_arm_steps(detected=True)
        elif name == 'find table':
            self._show_detection(detection)
            self.table_button.setEnabled(True)
            self.status.setText(f'{name} failed: {error}')
        elif name == 'dock pose':
            self._draw_table()
            self.table_button.setEnabled(True)
            self.dock_button.setEnabled(True)
        elif name == 'drive' and self.pipeline.dock is not None:  # it did not start to drive
            self.frozen = True
            self._show_dock(self.pipeline.dock)
            for button in (self.table_button, self.dock_button, self.drive_button,
                           self.move_button):
                button.setEnabled(True)
            self.status.setText(f'{name} failed: {error}')
        elif name in ('move', 'pick'):
            self.move_button.setEnabled(detection is not None and detection.targets is not None)

    def _on_stopped(self, message):
        # A partial move makes the old stereo views unsuitable for another pick.
        self.pipeline.wrist = self.pipeline.pick_pose = None
        self._disable_table_steps()
        if self._arrived:
            self._enable_arm_steps()
        else:
            self.pipeline.clear_table()
        self.stop_button.setEnabled(False)
        self.detect_and_pick_button.setEnabled(True)
        self.move_button.setEnabled(False)
        self.pick_button.setEnabled(False)
        self.status.setText(message)
