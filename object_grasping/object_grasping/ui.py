"""PyQt6 window: Kinect view with crop selection, detection overlay and the wrist result."""

import threading
import traceback

import cv2
import numpy as np
from PyQt6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen
from PyQt6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton, QVBoxLayout, QWidget)

from object_grasping.grasp_detection import GRASP_MODELS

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
    finished = pyqtSignal(str, object)  # job name, result
    failed = pyqtSignal(str, str)  # job name, error text

    def __init__(self):
        super().__init__()
        self._busy = threading.Lock()

    @property
    def busy(self):
        return self._busy.locked()

    def run(self, name, function, *args):
        if not self._busy.acquire(blocking=False):
            self.progress.emit('Busy, please wait ...')
            return False

        def job():
            try:
                result = function(*args, progress=self.progress.emit)
            except Exception as error:  # report every failure in the UI
                traceback.print_exc()
                self.failed.emit(name, str(error) or type(error).__name__)
            else:
                self.finished.emit(name, result)
            finally:
                self._busy.release()

        threading.Thread(target=job, daemon=True).start()
        return True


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
        self.prompt = QLineEdit()
        self.prompt.setPlaceholderText('Object prompt, e.g. "orange cube"')
        self.detect_button = QPushButton('Detect')
        self.move_button = QPushButton('Move to pre-grasp')
        self.move_button.setEnabled(False)
        self.pick_button = QPushButton('Pick')
        self.pick_button.setEnabled(False)
        self.release_button = QPushButton('Release')
        self.release_button.setToolTip('Open the claw')
        self.reset_button = QPushButton('Reset arm')
        self.live_button = QPushButton('Live view')
        self.grasp_model = QComboBox()
        for name, label in GRASP_MODELS.items():
            self.grasp_model.addItem(label, name)
        self.grasp_model.setCurrentIndex(max(0, self.grasp_model.findData(pipeline.grasp_model)))
        self.grasp_model.setToolTip('Grasp detection model for the wrist image')
        self.status = QLabel('Loading models ...')
        self.status.setWordWrap(True)

        views = QHBoxLayout()
        views.addWidget(self.kinect_view, 3)
        views.addWidget(self.wrist_view, 2)
        controls = QHBoxLayout()
        controls.addWidget(QLabel('Prompt:'))
        controls.addWidget(self.prompt, 1)
        for button in (self.detect_button, self.move_button, self.pick_button,
                       self.release_button, self.reset_button,
                       self.live_button):
            controls.addWidget(button)
        controls.addWidget(QLabel('Grasp model:'))
        controls.addWidget(self.grasp_model)
        layout = QVBoxLayout()
        layout.addLayout(views, 1)
        layout.addLayout(controls)
        layout.addWidget(self.status)
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)
        self.resize(1500, 650)

        self.worker = Worker()
        self.worker.progress.connect(self.status.setText)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)

        self.detect_button.clicked.connect(self._detect)
        self.prompt.returnPressed.connect(self._detect)
        self.move_button.clicked.connect(self._move)
        self.pick_button.clicked.connect(self._pick)
        self.release_button.clicked.connect(self._release)
        self.reset_button.clicked.connect(self._reset)
        self.live_button.clicked.connect(self._live)
        self.grasp_model.currentIndexChanged.connect(self._on_grasp_model)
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
            self.status.setText(str(error))
            return None

    def _live(self):
        self.frozen = False
        self.wrist_frozen = False
        self.move_button.setEnabled(False)
        self.pick_button.setEnabled(False)
        self._kinect_seq = self._wrist_seq = -1
        self.status.setText('Live view')

    # ---- actions ------------------------------------------------------------------------

    def _on_crop(self, crop):
        x, y, w, h = crop
        self.status.setText(f'Crop x={x} y={y} {w}x{h}')

    def _current_crop(self, image):
        h, w = image.shape[:2]
        if self.kinect_view.crop is None:
            return (0, 0, w, h)
        x, y, cw, ch = self.kinect_view.crop
        return (x, y, min(cw, w - x), min(ch, h - y))

    def _detect(self):
        prompt = self.prompt.text().strip()
        if not prompt:
            self.status.setText('Enter an object prompt first')
            return
        if self.worker.busy:
            self.status.setText('Busy, please wait ...')
            return
        if self.frozen and self.pipeline.detection is not None:
            image = self.pipeline.detection.image
        else:
            frame = self._safe_latest(self.node.kinect)
            if frame is None:
                self.status.setText('No Kinect image yet')
                return
            image = frame.image
        self.frozen = True
        self.move_button.setEnabled(False)
        self.pick_button.setEnabled(False)
        self.kinect_view.set_image(image)
        self.worker.run('detect', self.pipeline.detect, image, self._current_crop(image), prompt)

    def _on_click(self, x, y):
        detection = self.pipeline.detection
        if not self.frozen or detection is None or self.worker.busy:
            return
        cx, cy, cw, ch = detection.crop
        if not (cx <= x < cx + cw and cy <= y < cy + ch):
            return
        hits = [i for i, m in enumerate(detection.masks) if m[y - cy, x - cx]]
        if hits and hits[0] != detection.selected:
            self.move_button.setEnabled(False)
            self.pick_button.setEnabled(False)
            self.worker.run('select', lambda progress: self.pipeline.select(hits[0]))

    def _move(self):
        self.move_button.setEnabled(False)
        self.pick_button.setEnabled(False)
        self.worker.run('move', self.pipeline.move_to_pregrasp_and_match)

    def _pick(self):
        if self.worker.run('pick', self.pipeline.pick):
            self.move_button.setEnabled(False)
            self.pick_button.setEnabled(False)

    def _release(self):
        self.worker.run('release', self.pipeline.release)

    def _reset(self):
        if self.worker.run('reset', self.pipeline.reset_arm):
            self.pick_button.setEnabled(False)

    def _on_grasp_model(self):
        if self.worker.busy:
            self.grasp_model.setCurrentIndex(self.grasp_model.findData(self.pipeline.grasp_model))
            self.status.setText('Busy, please wait ...')
            return
        self.pipeline.grasp_model = self.grasp_model.currentData()
        if self.wrist_frozen and self.pipeline.wrist is not None:
            self.worker.run('grasp', self.pipeline.detect_grasp)

    # ---- results ------------------------------------------------------------------------

    def _show_detection(self, detection):
        image = overlay_masks(detection.image, detection.masks, detection.selected,
                              offset=detection.crop[:2])
        self.kinect_view.set_image(image)
        text = f'{len(detection.masks)} instance(s), selected score ' \
               f'{detection.scores[detection.selected]:.2f}'
        targets = detection.targets
        if targets is not None:
            pre, pg = targets.preliminary, targets.pre_grasp
            text += (f' | preliminary ({pre[0]:.3f}, {pre[1]:.3f}, {pre[2]:.3f}) m, '
                     f'pre-grasp ({pg[0]:.3f}, {pg[1]:.3f}, {pg[2]:.3f}) m '
                     f'from {targets.num_points} points')
        if len(detection.masks) > 1:
            text += ' | click another mask to select it'
        self.status.setText(text)
        self.move_button.setEnabled(targets is not None)

    def _on_finished(self, name, result):
        if name in ('detect', 'select'):
            self._show_detection(result)
        elif name in ('move', 'grasp'):
            correspondence, grasp, pick = result.correspondence, result.grasp, result.pick
            self.wrist_frozen = True
            self.wrist_view.text = (f'frozen | mask {int(correspondence.mask.sum())} px, '
                                    f'visibility {correspondence.visibility:.2f}')
            image = overlay_masks(result.image, [correspondence.mask], 0)
            if grasp is None:
                self.status.setText('At pre-grasp; object matched in the wrist image, '
                                    'but the mask is empty, so no grasp was detected')
            else:
                image = draw_grasp(image, grasp)
                cx, cy = grasp.center
                warning = '' if grasp.on_mask else ' | WARNING: grasp center is off the object'
                if pick is None:
                    pick_text = f'no pick pose: {result.pick_error}'
                else:
                    x, y, z = pick.position
                    source = 'points' if pick.near_center else \
                        'object points (none near the grasp center)'
                    pick_text = (f'pick pose ({x:.3f}, {y:.3f}, {z:.3f}) m, yaw '
                                 f'{np.degrees(pick.yaw):.0f} deg from {pick.num_points} {source}')
                self.status.setText(
                    f'At pre-grasp; {self.grasp_model.currentText()}: grasp at '
                    f'({cx:.0f}, {cy:.0f}) px, angle {np.degrees(grasp.angle):.0f} deg, '
                    f'opening {grasp.opening:.0f} px, jaw {grasp.jaw:.0f} px, '
                    f'score {grasp.score:.2f}{warning} | {pick_text}')
            self.wrist_view.set_image(image)
            self.move_button.setEnabled(True)
            self.pick_button.setEnabled(pick is not None)
        elif name == 'pick':
            self.status.setText(f'Picked and lifted; claw closed at {result:.2f}')
            self.move_button.setEnabled(True)
        elif name == 'release':
            self.status.setText(f'Claw opened to {result:.2f}')
        elif name == 'reset':
            self.status.setText('Arm at reset pose')
        elif name == 'load':
            self.status.setText('Models loaded. Drag a crop in the Kinect image, '
                                'enter a prompt and press Detect.')

    def _on_failed(self, name, error):
        self.status.setText(f'{name} failed: {error}')
        detection = self.pipeline.detection
        if name in ('detect', 'select') and detection is not None:
            self._show_detection(detection)
        elif name in ('move', 'pick'):
            self.move_button.setEnabled(detection is not None and detection.targets is not None)
