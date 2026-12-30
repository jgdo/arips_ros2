"""Client of the object skill server of object_grasping (/object_skills/...)."""

from dataclasses import dataclass
from typing import Any

from action_msgs.msg import GoalStatus
from arips_object_grasping_msgs.action import (
    DockAtObject, DriveToViewpoint, LocateObject, OpenClaw, PickObject, PrepareDrive, TiltKinect)

from arips_rai.actions import ActionFailed, ActionGroup, BlockingAction

PREFIX = '/object_skills/'
ACTIONS = {
    'prepare_drive': PrepareDrive,
    'tilt_kinect': TiltKinect,
    'drive_to_viewpoint': DriveToViewpoint,
    'locate_object': LocateObject,
    'dock_at_object': DockAtObject,
    'pick_object': PickObject,
    'open_claw': OpenClaw,
}
MISSING = ('the object skill server is not running. Start it with "ros2 launch object_grasping '
           'object_skills.launch.py", in the simulation with "ros2 launch arips_gazebo '
           'grasping.launch.py skills:=true"')
# The server names its skills, the model knows the tools of object_tools.py. Every tool that
# drives or picks folds the arm by itself.
TOOL_TEXTS = (
    ('Use prepare_drive before anything else', 'The arm is folded before the next step'),
    ('use prepare_drive before driving', 'it is folded before the next drive'),
    ('Use prepare_drive first', 'It is folded before the next drive'),
    ('locate_object', 'detect_object'),
    ('to about -45 deg', 'to the table'),
)


def tool_text(message: str) -> str:
    for old, new in TOOL_TEXTS:
        message = message.replace(old, new)
    return message.strip().rstrip('.')


@dataclass
class Outcome:
    ok: bool
    message: str    # of the server or the reason of the failure, without a full stop
    result: Any     # of the action, None if there is none
    ran: bool       # False: refused before anything happened


class SkillClient:
    """Runs one skill at a time. For stopping see ActionGroup."""

    def __init__(self, node, group: ActionGroup, **timeouts):
        self._group = group
        self._actions = {
            name: BlockingAction(node, group, action_type, PREFIX + name,
                                 'the object skill server', MISSING, **timeouts)
            for name, action_type in ACTIONS.items()}

    def run(self, name: str, **fields) -> Outcome:
        """Block until the skill has ended. fields are those of the action goal."""
        try:
            status, result = self._actions[name].run(ACTIONS[name].Goal(**fields))
        except ActionFailed as error:
            return Outcome(False, str(error), None, error.ran)
        message = tool_text(result.message)
        if status == GoalStatus.STATUS_SUCCEEDED and result.success:
            return Outcome(True, message, result, True)
        if self._group.stop_reason:
            message = self._group.stop_reason
        elif status == GoalStatus.STATUS_CANCELED:
            message = message or 'the skill was cancelled'
        # A busy server accepts the goal and ends it at once
        ran = not message.startswith('Busy') and 'nothing was moved' not in message
        return Outcome(False, message or 'no reason given', result, ran)
