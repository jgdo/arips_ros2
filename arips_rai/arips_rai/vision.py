"""Questions about camera images, for monitoring and diagnostics.

Every question is a request of its own, without the conversation, and only the text of the answer
goes into the conversation. An answer is an opinion on a picture: it never replaces a measured
result, and a failure (VisionError) never stops a command.
"""

import base64
import json
import re
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from openai import OpenAI, OpenAIError
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage

TOPICS = {'kinect': '/kinect/rgb/image_raw/compressed',
          'wrist': '/wrist_cam/image_rect/compressed'}
MAX_SIZE = 640  # [px] longer side of the image for the model
CROP_SIZE = 448
VERDICTS = ['yes', 'no', 'unclear']
YES_NO = re.compile(r'(is|are|was|were|do|does|did|has|have|can|could)\b', re.IGNORECASE)

SYSTEM = ('You check camera images of a mobile robot with an arm. Say only what you really see. '
          'First describe in one short sentence what matters for the question, then answer it. '
          'Answer "no" if something is not there, "unclear" only if the image does not show it well '
          'enough. Always write English.')
OPEN_SYSTEM = ('You look at camera images of a mobile robot with an arm. Answer the question about '
               'the image in one or two short sentences. Say only what you really see. Always '
               'write English.')
CLAW_VIEW = 'A gripper with two fingers comes into this image from the left edge. '
# By the name of the check. {object} is the description used for the detection.
QUESTIONS = {
    'visible': ('kinect', 'Is there a {object} in this image, at least partly visible?'),
    'outlined': ('kinect', 'Someone has circled one thing in this image. Could the circled thing '
                           'be a {object}? Compare its colors and shape. Answer "no" only if it is '
                           'clearly something else.'),
    'in_claw': ('wrist', CLAW_VIEW + 'Is the space between its two fingers filled by an object '
                '({object}), or is it empty, so that the background is visible between them? '
                'Answer "yes" if an object fills it.'),
    'lost': ('wrist', 'Is there a {object} somewhere in this image, for example on the robot or on '
                      'the floor? Say where it lies.'),
}
# Checks that run on their own. Only those that proved reliable in test/eval_vision.py.
AUTOMATIC = frozenset(QUESTIONS)


class VisionError(Exception):
    """The text is the reason."""


@dataclass
class Answer:
    verdict: str    # of VERDICTS, or '' if it was no yes/no question
    seen: str       # one sentence


def decoded(jpeg: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) if jpeg else None
    if image is None:
        raise VisionError('the camera image cannot be read')
    return image


def encoded(image: np.ndarray) -> bytes:
    return cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def scaled(jpeg: bytes, max_size: int = MAX_SIZE) -> bytes:
    """The image as JPEG with at most max_size pixels on the longer side."""
    image = decoded(jpeg)
    factor = max_size / max(image.shape[:2])
    if factor >= 1:
        return jpeg
    return encoded(cv2.resize(
        image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA))


def crop(jpeg: bytes, x: int, y: int, width: int, height: int) -> bytes:
    """A square around this part of the image, enlarged. A small object is not judged well in the
    whole image."""
    image = decoded(jpeg)
    rows, columns = image.shape[:2]
    side = min(max(3 * max(width, height), 48), rows, columns)
    left = min(max(x + (width - side) // 2, 0), columns - side)
    top = min(max(y + (height - side) // 2, 0), rows - side)
    part = image[top:top + side, left:left + side]
    return encoded(cv2.resize(part, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_CUBIC))


class VisionModel:
    """Asks the language model server about one image per request."""

    def __init__(self, base_url: str, model: str, timeout: float = 8.0):
        self._client = OpenAI(base_url=base_url, api_key='local', timeout=timeout, max_retries=0)
        self._props_url = base_url.rstrip('/').removesuffix('/v1') + '/props'
        self._model = model
        self._slot = None

    def _find_slot(self) -> int:
        """The last slot, so that the conversation in the first one stays cached."""
        if self._slot is None:
            try:
                with urllib.request.urlopen(self._props_url, timeout=2.0) as response:
                    props = json.load(response)
            except (OSError, ValueError) as error:
                raise VisionError('the language model server is not reachable') from error
            if not props.get('modalities', {}).get('vision'):
                raise VisionError('the language model was started without its vision file')
            self._slot = props['total_slots'] - 1
        return self._slot

    def ask(self, jpeg: bytes, question: str, yes_no: bool = True) -> Answer:
        slot = self._find_slot()
        url = 'data:image/jpeg;base64,' + base64.b64encode(scaled(jpeg)).decode()
        properties = {'seen': {'type': 'string', 'minLength': 15, 'maxLength': 300}}
        if yes_no:
            properties['answer'] = {'enum': VERDICTS}
        schema = {'type': 'object', 'additionalProperties': False,
                  'required': list(properties), 'properties': properties}
        try:
            response = self._client.chat.completions.create(
                model=self._model, temperature=0.0, max_tokens=200,
                messages=[{'role': 'system', 'content': SYSTEM if yes_no else OPEN_SYSTEM},
                          {'role': 'user', 'content': [
                              {'type': 'image_url', 'image_url': {'url': url}},
                              {'type': 'text', 'text': question}]}],
                response_format={'type': 'json_schema',
                                 'json_schema': {'name': 'answer', 'schema': schema}},
                extra_body={'id_slot': slot})
            answer = json.loads(response.choices[0].message.content)
            verdict = answer['answer'] if yes_no else ''
            seen = ' '.join(answer['seen'].split())
            seen += '' if seen.endswith(('.', '!', '?')) else '.'
        except (OpenAIError, ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            self._slot = None  # the server may have been restarted with other options
            raise VisionError(f'no usable answer about the image ({error!r:.200})') from error
        if yes_no and verdict not in VERDICTS:
            raise VisionError(f'no usable answer about the image ({verdict!r:.50})')
        return Answer(verdict, seen)


class Cameras:
    """Takes single images. Subscribes to a camera when it is used for the first time.

    The subscription stays: destroying it can disturb the executor, which may be handling an image.
    """

    def __init__(self, node, timeout: float = 2.0, max_age: float = 2.0):
        self._node = node
        self._timeout = timeout
        self._max_age = max_age
        self._changed = threading.Condition()
        self._newest = {}   # {camera: (message, number of messages)}
        self._subscriptions = {}

    def _on_image(self, camera: str, msg: CompressedImage) -> None:
        with self._changed:
            self._newest[camera] = msg, self._newest.get(camera, (None, 0))[1] + 1
            self._changed.notify_all()

    def take(self, camera: str) -> bytes:
        """JPEG that arrived after the call and was taken at most max_age before that."""
        with self._changed:
            if camera not in self._subscriptions:
                self._subscriptions[camera] = self._node.create_subscription(
                    CompressedImage, TOPICS[camera],
                    lambda msg: self._on_image(camera, msg),
                    QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
            count = self._newest.get(camera, (None, 0))[1]
            deadline = time.monotonic() + self._timeout
            age = None
            while (left := deadline - time.monotonic()) > 0:
                self._changed.wait(left)
                msg, number = self._newest.get(camera, (None, 0))
                if number == count:
                    continue
                count = number
                stamp = Time.from_msg(msg.header.stamp)
                age = (self._node.get_clock().now() - stamp).nanoseconds / 1e9
                if age <= self._max_age:
                    return bytes(msg.data)
        if age is not None:
            raise VisionError(f'the last image of the {camera} camera is {age:.0f} s old')
        raise VisionError(f'there is no image of the {camera} camera')


class VisionLog:
    """Keeps the images and answers of the last commands, one folder per command.

    Deletes only what it has created: folders with its own name pattern and marker file, and in
    them only files with its own names.
    """

    MARKER = 'answers.jsonl'
    FOLDER = re.compile(r'command_\d{8}_\d{6}_\d{6}')
    IMAGE = re.compile(r'\d{2,}_\w+\.jpg')

    def __init__(self, folder: Path, keep: int = 20):
        self._root = Path(folder).expanduser()
        self._keep = keep
        self._command = ''
        self._folder = None

    def start_command(self, text: str) -> None:
        self._command = text
        self._folder = None     # created with the first image

    def add(self, name: str, jpeg: bytes, **entry) -> None:
        if self._folder is None:
            folder = self._root / f'command_{datetime.now():%Y%m%d_%H%M%S_%f}'
            folder.mkdir(parents=True)
            self._write(folder, {'command': self._command})
            self._folder, self._images = folder, 0
            self._delete_old()
        self._images += 1
        image = f'{self._images:02d}_{name}.jpg'
        (self._folder / image).write_bytes(jpeg)
        self._write(self._folder, {'image': image, **entry})

    def _write(self, folder: Path, entry: dict) -> None:
        with open(folder / self.MARKER, 'a', encoding='utf-8') as file:
            file.write(json.dumps(entry, ensure_ascii=False) + '\n')

    def _delete_old(self) -> None:
        own = sorted(path for path in self._root.iterdir()
                     if self.FOLDER.fullmatch(path.name) and not path.is_symlink()
                     and (path / self.MARKER).is_file())
        for folder in own[:-self._keep]:
            for path in folder.iterdir():
                if self.IMAGE.fullmatch(path.name):
                    path.unlink()
            if [path.name for path in folder.iterdir()] == [self.MARKER]:
                (folder / self.MARKER).unlink()
                folder.rmdir()


class Vision:
    """The checks and the free question. All methods that ask raise VisionError."""

    def __init__(self, node, model: VisionModel, cameras: Cameras, log: VisionLog | None = None,
                 automatic=AUTOMATIC):
        self._logger = node.get_logger()
        self._model = model
        self._cameras = cameras
        self._log = log
        self.automatic = automatic

    def start_command(self, text: str) -> None:
        if self._log:
            self._log.start_command(text)

    def check(self, name: str, description: str, jpeg: bytes = b'') -> Answer:
        """Ask one of QUESTIONS about a new image, or about jpeg."""
        camera, question = QUESTIONS[name]
        return self._ask(name, jpeg or self._cameras.take(camera),
                         question.format(object=description))

    def look(self, camera: str, question: str) -> Answer:
        return self._ask('look', self._cameras.take(camera),
                         (CLAW_VIEW if camera == 'wrist' else '') + question,
                         bool(YES_NO.match(question.strip())) and ' or ' not in question)

    def _ask(self, name: str, jpeg: bytes, question: str, yes_no: bool = True) -> Answer:
        start = time.monotonic()
        entry = {'question': question}
        try:
            answer = self._model.ask(jpeg, question, yes_no)
            entry |= {'answer': answer.verdict, 'seen': answer.seen}
            self._logger.info(f'Vision {name}: {answer.verdict or "-"}. {answer.seen}')
            return answer
        except VisionError as error:
            entry['error'] = str(error)
            raise
        finally:
            entry['seconds'] = round(time.monotonic() - start, 2)
            self._save(name, jpeg, entry)

    def _save(self, name: str, jpeg: bytes, entry: dict) -> None:
        try:
            if self._log:
                self._log.add(name, jpeg, **entry)
        except OSError as error:
            self._logger.warning(f'The image was not saved: {error}')
