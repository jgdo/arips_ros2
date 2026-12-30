"""Steps of fetching an object, each with a text for the language model as result.

The rules that must always hold are checked here and not left to the model: the arm is folded
before every drive, the steps are in a possible order, and the attempts are limited.
"""

import math
import re
from dataclasses import dataclass

from geometry_msgs.msg import Point, Point32, PointStamped, Polygon
from rai.communication.ros2 import ROS2Connector
from std_msgs.msg import Header

from arips_rai.knowledge import Furniture, KnowledgeBook
from arips_rai.locations import LocationBook, name_key
from arips_rai.navigation import Navigator
from arips_rai.skills import Outcome, SkillClient
from arips_rai.task_memory import HeldObject, Pose, TaskMemory, same_pose
from arips_rai.vision import Answer, Vision, VisionError, crop

MAP = 'map'
ROBOT = 'arips_wheel_center'
AT_LOCATION = 0.3  # [m]
GIVE_UP = ('No attempts are left in this command. Call drive_back now, without any text. Tell the '
           'user only after that.')
# In German, the model otherwise said that the object lies on the floor or the table
ON_ROBOT = 'on top of the robot (German: "oben auf dem Roboter")'
SAY_SO = 'Say so in your last answer.'
TILT_DEG = {'table': -45.0, 'down': -90.0}


LANGUAGES = {
    'German': set('bitte bring bringe das dem den der die ein eine einen fahr fahre geh hol hole ich '
                  'im ins ist kannst leg mir nimm und vom wieder wo zu zum zur zurück'.split()),
    'English': set('a and are at back bring can come do drive drop fetch from get go i is it me my '
                   'need of on pick please the there to up what where you'.split()),
}


def language_of(text: str) -> str:
    """'German', 'English' or '' if unclear, such as for "ok"."""
    words = re.findall(r'\w+', text.casefold())
    hits = {language: sum(word in known for word in words)
            for language, known in LANGUAGES.items()}
    best = max(hits, key=hits.get)
    if hits[best] and list(hits.values()).count(hits[best]) == 1:
        return best
    return 'German' if re.search('[äöüß]', text.casefold()) else ''


@dataclass
class Target:
    name: str
    prompt: str
    expected: tuple[float, float, float] | None
    furniture: Furniture | None


@dataclass
class Detection:
    name: str
    table_found: bool


def _point(position) -> PointStamped:
    x, y, z = position
    return PointStamped(header=Header(frame_id=MAP), point=Point(x=x, y=y, z=z))


class Fetching:
    def __init__(self, connector: ROS2Connector, book: LocationBook, knowledge: KnowledgeBook,
                 memory: TaskMemory, navigator: Navigator, skills: SkillClient,
                 vision: Vision | None = None):
        self._connector = connector
        self._book = book
        self._knowledge = knowledge
        self.memory = memory
        self._navigator = navigator
        self._skills = skills
        self._vision = vision
        self._vision_works = True   # in this command
        self._target: Target | None = None
        # Valid until the robot moves
        self._detection: Detection | None = None
        self._docked = ''           # name of the object the robot is docked at
        self._at_viewpoint = False
        self._pose: Pose | None = None
        self._kinect = ''           # a key of TILT_DEG if known
        self._request = ''          # current command of the user
        self._stopped_pick = ''     # object that may be in the claw since a stopped pick

    def start_command(self, text: str) -> None:
        self._request = text
        self._vision_works = True
        if self._vision:
            self._vision.start_command(text)
        pose = self._robot_pose()
        if pose is None or self._pose is None or not same_pose(pose, self._pose):
            self._moved()  # somebody else may have moved the robot
        self.memory.start_command(text, pose, self._place_name(pose) if pose else '')

    def describe_state(self) -> str:
        """For the system prompt of every request, without coordinates."""
        pose = self._robot_pose(timeout=0.5)
        now = f'The robot is now here: {self._place_name(pose)}.\n' if pose else ''
        return now + self.memory.describe(pose)

    # Images

    def look(self, camera: str, question: str) -> str:
        """Free question of the model."""
        if self._navigator.group.stop_reason:
            return f'No image was taken: {self._navigator.group.stop_reason}.'
        view = {'table': ' The Kinect looks at what is in front of the robot.',
                'down': ' The Kinect looks straight down at the robot and the floor before it.'
                }.get(self._kinect, '') if camera == 'kinect' else ''
        try:
            answer = self._vision.look(camera, question)
        except VisionError as error:
            return f'No answer: {error}.'
        verdict = f' Answer: {answer.verdict}.' if answer.verdict else ''
        return f'In the image of the {camera} camera:{verdict} {answer.seen}{view}'

    def _check_image(self, name: str, title: str, jpeg: bytes = b'',
                     region: tuple = ()) -> Answer | None:
        """A second opinion, None if there is none. Never raises, moves nothing."""
        vision = self._vision
        if (vision is None or name not in vision.automatic or not self._vision_works
                or self._navigator.group.stop_reason):
            return None
        known = self._knowledge.find_object(title)
        try:
            return vision.check(
                name, known.prompt if known else title, crop(jpeg, *region) if region else jpeg)
        except VisionError as error:
            self._vision_works = False  # do not wait for it again
            self._connector.node.get_logger().warning(f'No image check: {error}')
            return None

    # Drives

    def drive(self, pose: Pose, name: str, back: bool = False) -> str:
        """Fold the arm, then drive to a pose. name is what the model calls the place.
        back: this is the way back already."""
        command = self.memory.command
        if command.drives >= self.memory.max_drives:
            return (f'The robot did not drive to {name}: {command.drives} drives are the limit '
                    'for one command. Tell the user.')
        prepared, note = self._prepare_drive()
        if not prepared.ok:
            return f'The robot did not drive to {name}: {prepared.message}.'
        self._save_place(name)
        command.moved = True
        command.drives += 1
        arrived, reason = self._navigator.drive_to_pose(*pose)
        self._moved()
        if arrived:
            command.reached.append(name)
            dropped = (f' {command.dropped} most likely still lies {ON_ROBOT}. {SAY_SO}'
                       if command.dropped else '')
            text = f'The robot arrived at {name}.{note}{self._lost_on_the_way(back)}{dropped}'
            if self.memory.held:
                # Without this, the model sometimes dropped the object without being asked to, or
                # kept it although it should bring it
                text += (f' The claw still holds {self.memory.held.name}. Open it now if '
                         'the user wanted the object to be brought or dropped here, else keep it. '
                         f'The request of the user was: "{self._request}"')
            return text
        return (f'The robot did not reach {name}: {reason}.{note} The rest of the request is '
                'cancelled. Tell the user the reason.')

    def drive_back(self, name: str) -> str:
        pose = self._robot_pose()
        place = self.memory.find_place(name) if name else self.memory.place_to_return_to(pose)
        if place is None:
            problem = (f"there is no single saved place '{name}'" if name
                       else 'the start of this command is not known')
            return f'The robot did not move: {problem}. {self.memory.describe_places()}'
        title = f'{place.label} ({place.name})'
        if pose is not None and same_pose(pose, place.pose):
            return (f'The robot did not move: it already stands at {title}. '
                    + self.memory.describe_places())
        return self.drive(place.pose, title, back=True)

    def _prepare_drive(self) -> tuple[Outcome, str]:
        """Also notices whether the claw has lost its object, or holds an unknown one."""
        outcome = self._skills.run('prepare_drive')
        note = ''
        if outcome.ok:
            self._kinect = 'down'
            held = self.memory.held
            if held and not outcome.result.holding:
                self.memory.held = None
                note = f' But the claw was already empty before the drive: {held.name} is lost.'
            elif not held and outcome.result.holding:
                self.memory.held = HeldObject(
                    self._stopped_pick or 'an unknown object', 'an unknown place')
            self._stopped_pick = ''
        return outcome, note

    def _lost_on_the_way(self, back: bool) -> str:
        """Whether the claw has lost its object during the drive. Moves nothing."""
        held = self.memory.held
        if held is None:
            return ''
        outcome = self._skills.run('prepare_drive')
        if not outcome.ok or outcome.result.holding:
            return ''
        self.memory.held = None
        next_step = '' if back else (
            ' Call drive_back now, without any text. Tell the user only after that.')
        return (f' But the claw is empty now: {held.name} was lost on the way. '
                f'{self._where_is(held.name)}{next_step}')

    def _where_is(self, name: str) -> str:
        """A lost object: the wrist camera looks down past the claw onto the robot."""
        seen = self._check_image('lost', name)
        if seen and seen.verdict == 'yes':
            return f'It seems to be visible in the image of the wrist camera: {seen.seen}'
        note = (' The image of the wrist camera does not show it.'
                if seen and seen.verdict == 'no' else '')
        return f'It is not known where it is, it may lie on the robot.{note}'

    def _moved(self) -> None:
        self._detection = None
        self._docked = ''
        self._at_viewpoint = False

    def _save_place(self, destination: str) -> None:
        pose = self._robot_pose()
        if pose is not None and not self._at_viewpoint:
            self.memory.save_place(
                pose, self._place_name(pose), f'before the drive to {destination}')

    def _robot_pose(self, timeout: float = 2.0) -> Pose | None:
        try:
            transform = self._connector.get_transform(MAP, ROBOT, timeout_sec=timeout).transform
        except Exception as error:  # tf2 has several unrelated exceptions for a missing frame
            self._connector.node.get_logger().warning(f'No robot pose: {error!r}')
            return None
        q = transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        return transform.translation.x, transform.translation.y, yaw

    def _place_name(self, pose: Pose) -> str:
        distance, name = min(
            ((math.hypot(loc.position.x - pose[0], loc.position.y - pose[1]), loc.names[0])
             for loc in self._book.locations), default=(math.inf, ''))
        if distance <= AT_LOCATION:
            return name
        if self._docked:
            furniture = self._target.furniture if self._target else None
            return f'at the {furniture.names[0]}' if furniture else 'at the table'
        return f'between locations, nearest: {name}' if name else 'no location'

    # Finding the object

    def drive_to_viewpoint(self, name: str, place: str) -> str:
        if self._stopped_pick:  # else it might search for what it holds
            prepared, _ = self._prepare_drive()
            if not prepared.ok:
                return f'The robot did not move: {prepared.message}.'
        if self.memory.held:
            return (f'The robot did not move: the claw still holds {self.memory.held.name}. '
                    'It can only fetch one object at a time.')
        if self._no_detections_left():
            return f'The robot did not move. {self._no_detections_left()}'
        target, problem = self._resolve(name, place)
        if target is None:
            return f'The robot did not move: {problem}'
        self._target = target
        self.memory.command.moved = True
        position = target.expected or (*target.furniture.center, target.furniture.height)
        self._save_place(f'the {target.furniture.names[0]}')
        tried = self.memory.command.tried.setdefault(name_key(target.name), [])
        outcome = self._skills.run(
            'drive_to_viewpoint', target=_point(position), tried=list(tried),
            furniture=Polygon(points=[Point32(x=x, y=y) for x, y in target.furniture.corners]))
        result = outcome.result
        if outcome.ran:
            self._kinect = 'down'
            if result is None or result.pose_found:
                self._moved()
                self._at_viewpoint = True
            if result is not None and result.pose_found:
                tried.append(result.pose)
        if outcome.ok:
            return (f'The robot stands at viewpoint {len(tried)} for {target.name}, looking at '
                    f'the {target.furniture.names[0]} from {result.distance:.1f} m. The Kinect '
                    'still looks straight down.')
        if result is not None and outcome.ran and not result.pose_found:
            return f'The robot did not move, no viewpoint was found: {outcome.message}.'
        return f'The robot is not at a viewpoint: {outcome.message}.'

    def _resolve(self, name: str, place: str) -> tuple[Target | None, str]:
        known = self._knowledge.find_object(name)
        furniture = self._knowledge.find_place(place) if place else None
        if known and (furniture is None or furniture is known.furniture):
            position = known.position
            expected = self.memory.seen_at(known.names[0]) or (
                (*position, known.furniture.height) if position else None)
            return Target(known.names[0], known.prompt, expected, known.furniture), ''
        if furniture is None:
            problem = (f"no furniture is known at '{place}'" if place else
                       f"it is not known where '{name}' is")
            return None, f'{problem}. {self._knowledge.describe()}'
        title, prompt = (known.names[0], known.prompt) if known else (name, name)
        return Target(title, prompt, self.memory.seen_at(title), furniture), ''

    def tilt_kinect(self, view: str) -> str:
        outcome = self._skills.run('tilt_kinect', tilt_deg=TILT_DEG[view])
        if not outcome.ok:
            if outcome.ran:
                self._kinect = ''
            return f'The Kinect was not tilted: {outcome.message}.'
        self._kinect = view
        return ('The Kinect looks at the table in front of the robot.' if view == 'table'
                else 'The Kinect looks straight down.')

    def _no_detections_left(self) -> str:
        used, limit = self.memory.command.detections, self.memory.max_detections
        return f'All {limit} detection attempts are used. {GIVE_UP}' if used >= limit else ''

    def detect(self, name: str) -> str:
        if self._no_detections_left():
            return f'Not searched. {self._no_detections_left()}'
        if self._kinect == 'down':
            return ('Not searched, no attempt used: the Kinect looks straight down. Tilt it to '
                    'the table first.')
        known = self._knowledge.find_object(name)
        title = known.names[0] if known else name
        if self._target is None or name_key(self._target.name) != name_key(title):
            self._target, _ = self._resolve(name, '')
            self._target = self._target or Target(name, name, None, None)
        target = self._target
        expected = {'expected': _point(target.expected)} if target.expected else {}
        outcome = self._skills.run('locate_object', prompt=target.prompt, **expected)
        if not outcome.ran:
            return f'Not searched, no attempt used: {outcome.message}.'
        if self._navigator.group.stop_reason:
            return f'The search did not finish: {outcome.message}.'
        memory = self.memory
        memory.command.detections += 1
        attempt = f'Detection attempt {memory.command.detections} of {memory.max_detections}'
        self._detection = None
        if not outcome.ok:
            end = GIVE_UP if self._no_detections_left() else 'Try another viewpoint.'
            image = bytes(outcome.result.image.data) if outcome.result else b''
            seen = self._check_image('visible', target.name, image) if image else None
            note = {'yes': 'But the camera image seems to show it: ',
                    'no': 'The camera image does not seem to show it either: ',
                    }.get(seen.verdict, '') if seen else ''
            note = f'{note}{seen.seen} ' if note else ''
            return f'{attempt}: {target.name} not found: {outcome.message}. {note}{end}'
        result = outcome.result
        p = result.position.point
        target.expected = (p.x, p.y, p.z)
        memory.see(target.name, target.expected)
        self._detection = Detection(target.name, result.table_found)
        self._pose = self._robot_pose()
        table = ('' if result.table_found else ' But no table was found below it, which docking '
                 'needs. Detect it again from another viewpoint.')
        region = result.region
        seen = self._check_image(
            'outlined', target.name, bytes(result.image.data),
            (region.x_offset, region.y_offset, region.width, region.height)
        ) if region.width else None
        note = {'yes': f' The camera image confirms that it is {target.name}.',
                'no': f' But in the camera image, what was found does not look like {target.name}: '
                      f'{seen.seen} It may be something else.',
                }.get(seen.verdict, '') if seen else ''
        return f'{attempt}: {target.name} found. {outcome.message}.{note}{table}'

    # Grasping it

    def dock(self) -> str:
        if self.memory.held:
            return (f'The robot did not move: the claw still holds {self.memory.held.name}.')
        if self._detection is None:
            return ('The robot did not move: no object was detected since the last drive. '
                    'Detect it first.')
        if not self._detection.table_found:
            return ('The robot did not move: no table was found below the object. Detect it '
                    'again from another viewpoint.')
        name = self._detection.name
        outcome = self._skills.run('dock_at_object')
        if outcome.ran:
            self._moved()
            self._kinect = 'down'
        if not outcome.ok:
            return f'The robot is not docked: {outcome.message}.'
        self._docked = name
        self._pose = self._robot_pose()
        gap = '' if outcome.result.docked else ' There is a gap to the table, try to pick anyway.'
        return f'The robot stands at the table in front of {name}. {outcome.message}.{gap}'

    def pick(self) -> str:
        memory = self.memory
        if memory.held:
            return f'Nothing done: the claw already holds {memory.held.name}.'
        if not self._docked:
            return 'Nothing done: the robot is not docked at an object. Detect it and dock first.'
        used, limit = memory.command.picks, memory.max_picks
        if used >= limit:
            return f'Nothing done: all {limit} pick attempts are used. {GIVE_UP}'
        name = self._docked
        outcome = self._skills.run('pick_object')
        if not outcome.ran:
            return f'Not picked, no attempt used: {outcome.message}.'
        self._kinect = 'down'
        if self._navigator.group.stop_reason:
            self._stopped_pick = name
            return (f'The pick did not finish: {outcome.message}. It is not known whether the '
                    f'claw holds {name}.')
        memory.command.picks += 1
        attempt = f'Pick attempt {memory.command.picks} of {limit}'
        if outcome.ok:
            pose = self._robot_pose()
            memory.held = HeldObject(name, self._place_name(pose) if pose else 'the table')
            memory.forget(name)
            seen = self._check_image('in_claw', name)
            note = {'yes': f' The wrist camera agrees: {seen.seen}',
                    'no': f' But in the wrist camera image the claw seems to be empty: {seen.seen}',
                    }.get(seen.verdict, '') if seen else ''
            # After so many steps the model tends to forget what exactly it was asked for
            return (f'{attempt}: the claw holds {name} now. {outcome.message}.{note} The robot is '
                    f'still at the table. The request of the user was: "{self._request}"')
        result = outcome.result
        if result and result.failed_stage in ('detect', 'fold'):
            self._docked = ''  # the object is not there anymore, picking again is useless
        stage = f' at the stage "{result.failed_stage}"' if result and result.failed_stage else ''
        text = f'{attempt} failed{stage}: {outcome.message}.'
        if memory.command.picks >= limit:
            return f'{text} {GIVE_UP}'
        return f'{text} The robot is still at the table.'

    def open_claw(self) -> str:
        seen = self._check_image('in_claw', self.memory.held.name) if self.memory.held else None
        outcome = self._skills.run('open_claw')
        if not outcome.ok:
            return f'The claw was not opened: {outcome.message}.'
        held, self.memory.held = self.memory.held, None
        self._stopped_pick = ''
        dropped = outcome.result.was_holding
        if held and dropped:
            pose = self._robot_pose()
            place = f' at this place: {self._place_name(pose)}' if pose else ''
            # An object is only held with the arm folded, and then the claw is above the robot
            lies = (f' {held.name} most likely lies {ON_ROBOT} now and rides along with it '
                    f'until the user takes it off. {SAY_SO}')
            self.memory.command.dropped = held.name
            note = (' But before that, the claw seemed to be empty in the wrist camera image: '
                    f'{seen.seen}' if seen and seen.verdict == 'no' else '')
            return f'The claw is open and has dropped {held.name}{place}.{lies}{note}'
        if held:
            return (f'The claw is open, but it was already empty: {held.name} was lost on the '
                    f'way. {self._where_is(held.name)}')
        return 'The claw is open. ' + ('Something fell out.' if dropped else 'It was empty.')
