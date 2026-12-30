"""What the agent remembers between tool calls and commands. Lost when the agent ends.

Code keeps the numbers. The language model sees and passes labels such as P2 only.
"""

import math
import threading
from dataclasses import dataclass, field

from arips_rai.locations import name_key

Pose = tuple[float, float, float]  # x, y, yaw [rad] in the map


@dataclass
class Place:
    label: str
    pose: Pose
    name: str       # location name, or a description if the robot was not at a location
    reason: str


@dataclass
class HeldObject:
    name: str
    picked_up_at: str


@dataclass
class CommandState:
    start: Place | None = None
    detections: int = 0
    picks: int = 0
    moved: bool = False     # a drive was tried in this command
    drives: int = 0         # to named locations and saved places
    dropped: str = ''       # object that the claw has let go
    reached: list[str] = field(default_factory=list)
    # Viewpoints tried per object
    tried: dict[str, list] = field(default_factory=dict)


def same_pose(a: Pose, b: Pose) -> bool:
    """Whether driving from one to the other is not worth it."""
    turn = math.remainder(a[2] - b[2], 2 * math.pi)
    return math.hypot(a[0] - b[0], a[1] - b[1]) < 0.2 and abs(turn) < math.radians(15)


class TaskMemory:
    max_places = 10
    max_detections = 3
    max_picks = 3
    max_drives = 12

    def __init__(self):
        self._lock = threading.RLock()
        self._places: list[Place] = []
        self._next_label = 1
        self.command = CommandState()
        self.held: HeldObject | None = None
        # Positions (x, y, z) in the map by object
        self._seen: dict[str, tuple[str, tuple[float, float, float]]] = {}

    def start_command(self, text: str, pose: Pose | None, name: str) -> None:
        with self._lock:
            self.command = CommandState()
            if pose is not None:
                self.command.start = self.save_place(pose, name, f'start of the command "{text}"')

    def save_place(self, pose: Pose, name: str, reason: str) -> Place:
        """Remember the pose, unless it is still that of the newest place."""
        with self._lock:
            if self._places and same_pose(self._places[-1].pose, pose):
                return self._places[-1]
            place = Place(f'P{self._next_label}', pose, name, reason)
            self._next_label += 1
            self._places.append(place)
            while len(self._places) > self.max_places:
                # Never forget where the current command started
                self._places.pop(1 if self._places[0] is self.command.start else 0)
            return place

    def find_place(self, name: str) -> Place | None:
        """By label, or by location name if only one place has it."""
        key = name_key(name)
        with self._lock:
            found = [place for place in self._places if name_key(place.label) == key]
            found = found or [place for place in self._places if name_key(place.name) == key]
            return found[0] if len(found) == 1 else None

    def previous_place(self, pose: Pose) -> Place | None:
        """The newest saved place that is somewhere else than pose."""
        with self._lock:
            return next((place for place in reversed(self._places)
                         if not same_pose(place.pose, pose)), None)

    def see(self, name: str, position: tuple[float, float, float]) -> None:
        with self._lock:
            self._seen[name_key(name)] = (name, position)

    def forget(self, name: str) -> None:
        with self._lock:
            self._seen.pop(name_key(name), None)

    def seen_at(self, name: str) -> tuple[float, float, float] | None:
        with self._lock:
            return self._seen.get(name_key(name), (None, None))[1]

    def describe_places(self) -> str:
        with self._lock:
            if not self._places:
                return 'Saved places: []'
            return 'Saved places, oldest first:\n' + '\n'.join(
                f'- {place.label}: {place.name}, {place.reason}' for place in self._places)

    def place_to_return_to(self, pose: Pose | None) -> Place | None:
        """What "back" means: the start of the command, or before its first drive the place
        where the robot was before."""
        start = self.command.start
        if start and pose and not self.command.moved and same_pose(start.pose, pose):
            return self.previous_place(pose) or start
        return start

    def describe(self, pose: Pose | None = None) -> str:
        """For the language model, without coordinates. pose is that of the robot."""
        with self._lock:
            back = self.place_to_return_to(pose)
            lines = [self.describe_places(),
                     f'drive_back without a place goes to {back.label} ({back.name}).' if back
                     else 'Where the current command started is not known.',
                     f'In the claw: {self.held.name}, picked up at {self.held.picked_up_at}.'
                     if self.held else 'In the claw: nothing.']
            if self.command.reached:
                lines.append('Places reached in this command, in this order: '
                             f'{", ".join(self.command.reached)}.')
            if self._seen:
                names = ', '.join(name for name, _ in self._seen.values())
                lines.append(f'Seen since the start: {names}.')
            lines.append(
                f'Attempts used in this command: {self.command.detections} of '
                f'{self.max_detections} detections, {self.command.picks} of {self.max_picks} '
                'picks.')
            return '\n'.join(lines)
