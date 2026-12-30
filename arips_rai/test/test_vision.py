"""Image questions against a fake model server and a fake camera, without the language model.

Needs rai_core: run it with the Python of .venv-rai.
"""

import base64
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

pytest.importorskip('rai')
os.environ.setdefault('ROS_DOMAIN_ID', '42')

import rclpy  # noqa: E402
from builtin_interfaces.msg import Time  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import CompressedImage  # noqa: E402

from arips_rai import vision  # noqa: E402
from arips_rai.vision import (  # noqa: E402
    QUESTIONS, Answer, Cameras, Vision, VisionError, VisionLog, VisionModel, crop)


def picture(width=640, height=480) -> bytes:
    return cv2.imencode('.jpg', np.full((height, width, 3), 90, np.uint8))[1].tobytes()


def size_of(jpeg: bytes) -> tuple[int, int]:
    height, width = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape[:2]
    return width, height


class FakeServer:
    """The two addresses of llama-server that are used."""

    def __init__(self):
        self.requests = []
        self.content = json.dumps({'seen': 'A cube.', 'answer': 'yes'})
        self.status = 200
        self.delay = 0.0
        self.vision = True
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.answer({'total_slots': 2, 'modalities': {'vision': fake.vision}})

            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
                fake.requests.append((self.path, json.loads(body)))
                time.sleep(fake.delay)
                self.answer({'id': '1', 'object': 'chat.completion', 'created': 1, 'model': 'x',
                             'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {
                                 'role': 'assistant', 'content': fake.content}}]}, fake.status)

            def answer(self, data, status=200):
                body = json.dumps(data).encode()
                try:
                    self.send_response(status)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass  # the client did not wait

            def log_message(self, *args):
                pass

        self.http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.http.server_port}/v1'
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def server():
    fake = FakeServer()
    yield fake
    fake.http.shutdown()
    fake.http.server_close()


def test_question_is_one_stateless_request(server):
    model = VisionModel(server.url, 'qwen')
    for _ in range(2):
        assert model.ask(picture(1280, 960), 'Is it?') == Answer('yes', 'A cube.')
    path, body = server.requests[1]
    assert path == '/v1/chat/completions' and body['id_slot'] == 1
    assert [message['role'] for message in body['messages']] == ['system', 'user']
    image, text = body['messages'][1]['content']
    assert text['text'] == 'Is it?'
    jpeg = base64.b64decode(image['image_url']['url'].removeprefix('data:image/jpeg;base64,'))
    assert size_of(jpeg) == (640, 480)
    schema = body['response_format']['json_schema']['schema']
    assert schema['properties']['answer']['enum'] == ['yes', 'no', 'unclear']


@pytest.mark.parametrize('question, yes_no', [
    ('Is there a cup?', True), ('do you see it?', True), ('What is there?', False),
    ('Is it red or green?', False), ('Island?', False)])
def test_look_asks_for_a_verdict_only_if_it_fits(server, question, yes_no):
    server.content = json.dumps({'seen': 'A cup.'} | ({'answer': 'no'} if yes_no else {}))
    node = SimpleNamespace(get_logger=lambda: SimpleNamespace(info=lambda text: None))
    cameras = SimpleNamespace(take=lambda camera: picture())
    checks = Vision(node, VisionModel(server.url, 'qwen'), cameras)
    assert checks.look('kinect', question) == Answer('no' if yes_no else '', 'A cup.')
    schema = server.requests[0][1]['response_format']['json_schema']['schema']
    assert ('answer' in schema['required']) == yes_no


@pytest.mark.parametrize('content', [
    'yes', '{"seen": "x"}', '{"seen": "x", "answer": "maybe"}', '[]', '', None,
    '{"seen": null, "answer": "yes"}'])
def test_useless_answers(server, content):
    server.content = content
    with pytest.raises(VisionError):
        VisionModel(server.url, 'qwen').ask(picture(), 'Is it?')


def test_server_failures(server):
    model = VisionModel(server.url, 'qwen', timeout=0.3)
    server.delay = 1.5
    start = time.monotonic()
    with pytest.raises(VisionError):
        model.ask(picture(), 'Is it?')
    assert time.monotonic() - start < 1.0
    server.delay, server.status = 0.0, 500
    with pytest.raises(VisionError):
        model.ask(picture(), 'Is it?')
    assert len(server.requests) == 2  # no retries
    server.vision = False
    with pytest.raises(VisionError, match='without its vision file'):
        model.ask(picture(), 'Is it?')
    with pytest.raises(VisionError, match='not reachable'):
        VisionModel('http://127.0.0.1:9/v1', 'qwen').ask(picture(), 'Is it?')
    with pytest.raises(VisionError, match='cannot be read'):
        server.vision = True
        model.ask(b'no jpeg', 'Is it?')


@pytest.mark.parametrize('region', [(300, 200, 20, 10), (0, 0, 5, 5), (600, 440, 40, 40),
                                    (0, 0, 640, 480)])
def test_crop_stays_inside(region):
    assert size_of(crop(picture(), *region)) == (vision.CROP_SIZE,) * 2


def test_cameras_refuse_old_images(monkeypatch):
    monkeypatch.setitem(vision.TOPICS, 'kinect', '/test_vision/image')
    context = rclpy.Context()   # another test may have the default one
    rclpy.init(context=context)
    node = rclpy.create_node('test_vision', context=context)
    executor = MultiThreadedExecutor(3, context=context)
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    publisher = node.create_publisher(
        CompressedImage, '/test_vision/image', qos_profile_sensor_data)
    age, publishing = [0], [False]

    def publish():
        if publishing[0]:
            stamp = node.get_clock().now().nanoseconds - age[0] * 10**9
            message = CompressedImage(data=b'image')
            message.header.stamp = Time(sec=stamp // 10**9, nanosec=stamp % 10**9)
            publisher.publish(message)
    node.create_timer(0.02, publish)
    cameras = Cameras(node, timeout=1.0)
    try:
        with pytest.raises(VisionError, match='no image of the kinect'):
            cameras.take('kinect')
        publishing[0] = True
        for _ in range(10):
            assert cameras.take('kinect') == b'image'
        age[0] = 60
        with pytest.raises(VisionError, match='60 s old'):
            cameras.take('kinect')
        assert publisher.get_subscription_count() == 1
    finally:
        executor.shutdown()
        rclpy.shutdown(context=context)


def test_log_keeps_the_last_commands_only(tmp_path):
    foreign = tmp_path / 'command_20200101_000000_000000'   # own name, but no marker
    foreign.mkdir()
    (foreign / 'photo.jpg').write_text('mine')
    (tmp_path / 'notes').mkdir()
    log = VisionLog(tmp_path, keep=3)
    for i in range(6):
        log.start_command(f'command {i}')
        log.add('look', b'jpeg', answer='yes')
        if i == 0:
            first = log._folder
            (first / 'added_by_somebody.txt').write_text('keep')
        log.add('in_claw', b'jpeg', answer='no')
    log.start_command('without an image')
    own = sorted(path for path in tmp_path.iterdir()
                 if (path / log.MARKER).is_file() and path != first)
    assert len(own) == 3
    lines = [json.loads(line) for line in (own[-1] / log.MARKER).read_text().splitlines()]
    assert lines == [{'command': 'command 5'}, {'image': '01_look.jpg', 'answer': 'yes'},
                     {'image': '02_in_claw.jpg', 'answer': 'no'}]
    assert (own[-1] / '02_in_claw.jpg').read_bytes() == b'jpeg'
    assert (foreign / 'photo.jpg').exists() and (tmp_path / 'notes').exists()
    # A folder with a file of somebody else stays, only the own images go
    assert sorted(p.name for p in first.iterdir()) == ['added_by_somebody.txt', log.MARKER]


def test_unwritable_log_does_not_matter(server, tmp_path):
    (tmp_path / 'file').write_text('')
    messages = []
    logger = SimpleNamespace(info=messages.append, warning=messages.append)
    checks = Vision(SimpleNamespace(get_logger=lambda: logger), VisionModel(server.url, 'qwen'),
                    None, VisionLog(tmp_path / 'file' / 'log'))
    checks.start_command('test')
    assert checks.check('visible', 'cup', picture()).verdict == 'yes'
    assert 'not saved' in messages[-1]
    assert QUESTIONS['visible'][1].format(object='cup') in str(server.requests[-1])
