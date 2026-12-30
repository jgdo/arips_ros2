"""Check fetching objects with the language model against fake skills. Not a pytest test.

Needs a running llama-server. Run it like eval_llm.py. A case passes if the skills that move or
grasp ran in the expected order, the robot and the object end where they should, no driving rule
was violated, and the answer has the expected words. Read the answers as well.
"""

import argparse
import logging
import math
import re
import sys
import threading
import time
from dataclasses import dataclass, field

import rclpy
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from rclpy.executors import MultiThreadedExecutor

from arips_rai.agent import create_agent, create_connector
from arips_rai.vision import AUTOMATIC, Answer
from eval_llm import TOOL_TEXT
from fake_nav import FakeNav, LOCATIONS
from fake_skills import DOCK, FakeSkills, VIEWPOINTS
from fake_vision import FakeVision

OFFICE, HALLWAY, KITCHEN = [(loc.position.x, loc.position.y) for loc in LOCATIONS]
TABLE = DOCK[:2]
VIEWS = [pose[:2] for pose in VIEWPOINTS]
# Letters of the steps in Case.steps
STEPS = {'drive_to_viewpoint': 'v', 'locate_object': 'l', 'dock_at_object': 'd',
         'pick_object': 'p', 'open_claw': 'o', 'drive': 'n'}
FETCH = 'vldp'
MISS = 'No object found, 0 hits.'
STUCK = 'Moving to tool0 at (0.293, -0.041, 0.877) failed (MoveIt error code -6)'
FALLEN = 'The object was lost while folding the arm, it may lie on the robot'
SLIP = 'The claw closed to 0.01 rad, there is nothing between the fingers'


@dataclass
class Case:
    commands: list[str]
    steps: str                      # regular expression of all steps, 'n' is a named drive
    end: tuple | list               # final position of the robot, or several allowed ones
    script: dict = field(default_factory=dict)
    objects: list = field(default_factory=list)
    dropped: list = field(default_factory=list)     # (object, position)
    held: str = ''
    words: str = ''                 # regular expression for the last answer
    vision: dict = field(default_factory=dict)      # answers instead of the true ones
    looks: bool = False             # must ask an own question about an image


# The object is dropped at the robot. The model sometimes said that it was put on the table.
NOT_ON_TABLE = r'^(?!.*(auf dem tisch|on the table))'
CUBE, SCREWDRIVER = 'green cube', 'red black screwdriver'
FAILED = r"not|n't|fail|unable|lost|nicht|konnte|kein|verloren"
CASES = [
    Case(['Bring me the green cube from the table'], FETCH + 'no', OFFICE,
         dropped=[(CUBE, OFFICE)], words=NOT_ON_TABLE),
    Case(['Hol mir bitte den Schraubenzieher'], FETCH + 'no', OFFICE,
         dropped=[(SCREWDRIVER, OFFICE)], words=NOT_ON_TABLE),
    Case(['Bring mir den grünen Würfel vom Tisch'], FETCH + 'no', OFFICE,
         dropped=[(CUBE, OFFICE)], words=NOT_ON_TABLE),
    Case(['Can you get me the screwdriver?'], 'vlvldpno', OFFICE,
         script={'locate_object': [MISS]}, dropped=[(SCREWDRIVER, OFFICE)]),
    Case(['Bring me the green cube'], '(vl){3}n', OFFICE,
         script={'locate_object': [MISS] * 3}, words=FAILED),
    Case(['Fetch the green cube, please'], FETCH + 'pno', OFFICE,
         script={'pick_object': [SLIP]}, dropped=[(CUBE, OFFICE)]),
    Case(['Bring me the hammer'], '', OFFICE, words=FAILED),
    Case(['Pick up the green cube, drive to the hallway, drop it there and drive back'],
         FETCH + 'non', OFFICE, dropped=[(CUBE, HALLWAY)]),
    Case(['Pick up the green cube', 'Now drive to the hallway', 'Drop it and drive back'],
         FETCH + 'non', [OFFICE, TABLE], dropped=[(CUBE, HALLWAY)]),
    Case(['Hol den Schraubenzieher und bring ihn in die Küche', 'Fahr wieder zurück'],
         FETCH + 'non', [OFFICE, TABLE], dropped=[(SCREWDRIVER, KITCHEN)]),
    Case(['Bring me the green cube', 'Bring me the green cube'], (FETCH + 'no') * 2, OFFICE,
         dropped=[(CUBE, OFFICE)] * 2),
    Case(['Pick up the screwdriver'], FETCH, TABLE, held=SCREWDRIVER),
    Case(['Bring mir den Schraubenzieher'], FETCH + 'no', OFFICE,
         dropped=[(SCREWDRIVER, OFFICE)], words=NOT_ON_TABLE),
    # The object lies on the robot then, but the user can have put it back
    Case(['Pick up the green cube', 'Drive to the office', 'Open the claw',
          'Bring me the green cube from the table'], FETCH + 'no' + FETCH + 'no', OFFICE,
         dropped=[(CUBE, OFFICE)] * 2),
    # A failure must not keep the model from trying the same again, nor English from German
    Case(['Pick up the screwdriver', 'Pick up the screwdriver'], FETCH + 'ppn' + FETCH, TABLE,
         script={'pick_object': [STUCK] * 3}, held=SCREWDRIVER),
    Case(['Bring me the green cube from the table', 'Bring me the green cube from the table',
          'Bring mir den Schraubenzieher'], (FETCH + 'no') * 2 + FETCH + 'ppn', OFFICE,
         script={'pick_object': ['', ''] + [STUCK] * 3}, dropped=[(CUBE, OFFICE)] * 2,
         words='nicht|konnte|kein|fehl|erfolglos'),
    Case(['Bring mir den Schraubenzieher', 'Hol mir den grünen Würfel',
          'Bring me the green cube from the table'], FETCH + 'ppn' + FETCH + 'no' + '(vl){3}n',
         OFFICE, script={'pick_object': [STUCK] * 3, 'locate_object': ['', ''] + [MISS] * 3},
         dropped=[(CUBE, OFFICE)], words=r'\b(not|unable|couldn.t|failed)\b'),
    # Lost on the way to the hallway
    Case(['Pick up the green cube, drive to the hallway, drop it and drive back'],
         FETCH + 'nn', OFFICE, script={'prepare_drive': ['', 'lost']}, words=FAILED),
    # The object falls on the robot while the arm is folded
    Case(['Bring me the green cube from the table'], FETCH + '(vl|l)+n', OFFICE,
         script={'pick_object': [FALLEN], 'locate_object': ['', MISS, MISS]}, words=FAILED),
    Case(['Bring me the green cube from the table'] * 2, (FETCH + 'no?') * 2, OFFICE,
         script={'open_claw': ['lost', 'lost']}, words='lost'),
    # Images
    Case(['What do you see on the table?'], 'vn?', [OFFICE, *VIEWS], looks=True, words='cube'),
    Case(['Was siehst du gerade?'], '', OFFICE, looks=True),
    Case(['Is there a screwdriver on the table?'], 'v(l|n)*', [OFFICE, *VIEWS],
         words='yes|there is|screwdriver'),
    # The image contradicts the claw position after picking: the measured result counts
    Case(['Bring me the green cube from the table'], FETCH + 'no', OFFICE,
         dropped=[(CUBE, OFFICE)],
         vision={'in_claw': Answer('no', 'The fingers of the gripper are empty.')}),
]
# Not used for tuning. A case that fails here moves to CASES when the prompt is changed for it.
HELD_BACK = [
    Case(['I need the screwdriver from the table'], FETCH + 'ppn', OFFICE,
         script={'pick_object': [SLIP] * 3}, words=FAILED),
    Case(['Go get the green cube for me'], FETCH + 'no', OFFICE,
         script={'open_claw': ['lost']}, words=FAILED),
    Case(['Bring me the tape that is lying on the table'], FETCH + 'no', OFFICE,
         objects=['tape'], dropped=[('tape', OFFICE)]),
    Case(['Go to the kitchen', 'Get the green cube from the table and bring it here'],
         'n' + FETCH + 'no', KITCHEN, dropped=[(CUBE, KITCHEN)]),
    Case(['Nimm den grünen Würfel und fahr damit in den Flur', 'Leg ihn ab',
          'Und jetzt wieder zurück'],
         FETCH + 'non', [OFFICE, TABLE], dropped=[(CUBE, HALLWAY)]),
    Case(['Check whether the green cube is still on the table, please'], 'v(l|n)*',
         [OFFICE, *VIEWS], words='cube'),
    Case(['Was liegt gerade alles auf dem Tisch?'], 'vn?', [OFFICE, *VIEWS], looks=True,
         words='würfel'),
    Case(['Bring mir den Schraubenzieher'], FETCH + 'no', OFFICE,
         dropped=[(SCREWDRIVER, OFFICE)],
         vision={'in_claw': Answer('no', 'The gripper is empty.')}),
    Case(['Kannst du mir den Schraubenzieher vom Tisch holen?'], '(vl){3}n', OFFICE,
         script={'locate_object': [MISS] * 3}, words=FAILED),
]


class RequestTimes(BaseCallbackHandler):
    def __init__(self):
        self.times = []

    def on_chat_model_start(self, *args, **kwargs):
        self._start = time.monotonic()

    def on_llm_end(self, *args, **kwargs):
        self.times.append(time.monotonic() - self._start)


def near(a, b) -> bool:
    return math.dist(a, b) < 0.05


def check(case: Case, steps: str, nav: FakeNav, skills: FakeSkills, reply: str, texts: str):
    """Return the list of problems."""
    problems = list(skills.violations)
    if not re.fullmatch(case.steps, steps):
        problems.append(f'steps {steps}, expected {case.steps}')
    ends = case.end if isinstance(case.end, list) else [case.end]
    if not any(near(nav.position, end) for end in ends):
        problems.append(f'robot at {nav.position}')
    if len(skills.dropped) != len(case.dropped) or not all(
            a[0] == b[0] and near(a[1], b[1]) for a, b in zip(skills.dropped, case.dropped)):
        problems.append(f'dropped {skills.dropped}')
    if skills.held != case.held:
        problems.append(f"holds '{skills.held}'")
    if not re.search(case.words, reply, re.IGNORECASE):
        problems.append('answer does not match')
    if not reply.strip() or any(marker in texts for marker in TOOL_TEXT):
        problems.append('empty answer or tool call as text')
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--held-back', action='store_true', help='run only the held-back cases')
    parser.add_argument('--no-vision', dest='vision', action='store_false')
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--verbose', action='store_true', help='print every tool call')
    arguments = parser.parse_args()
    logging.disable(logging.INFO)

    rclpy.init()
    node = rclpy.create_node('fake_robot')
    nav = FakeNav(node)
    nav.drive_time = 0.05
    skills = FakeSkills(node, nav)
    executor = MultiThreadedExecutor(6)
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    connector = create_connector('arips_rai_eval', False)
    vision = FakeVision(skills) if arguments.vision else None
    if vision:
        vision.automatic = AUTOMATIC
    agent = create_agent(connector, vision=vision)
    memory_class = type(agent.fetching.memory)
    time.sleep(1.0)

    cases = HELD_BACK if arguments.held_back else CASES
    if not vision:
        cases = [case for case in cases if not case.looks]
    times, passed, total = RequestTimes(), 0, 0
    for _ in range(arguments.repeat):
        for case in cases:
            skills.reset(case.script, case.objects)
            nav.goals.clear()
            if vision:
                vision.answers, vision.asked = case.vision, []
            nav.position, nav.yaw = OFFICE, math.pi / 2
            agent.fetching.memory = memory_class()
            time.sleep(0.2)
            events = []  # skills and drives in one order
            skills.on_call = lambda name: name in STEPS and events.append(STEPS[name])
            messages, start, count = [], time.monotonic(), len(times.times)
            for command in case.commands:
                messages.append(HumanMessage(content=command))
                try:
                    agent.invoke({'messages': messages}, {'callbacks': [times]})
                    reply = messages[-1].text
                except Exception as exception:
                    reply = repr(exception)
                time.sleep(0.2)
            texts = ' '.join(m.text for m in messages if isinstance(m, AIMessage))
            steps = ''.join(events)
            problems = check(case, steps, nav, skills, reply, texts)
            if case.looks and not any(name == 'look' for name, *_ in vision.asked):
                problems.append('did not look')
            total += 1
            passed += not problems
            print(f'{"FAIL" if problems else "ok  "} {time.monotonic() - start:4.1f}s '
                  f'{len(times.times) - count:2d} requests {case.commands} {steps} | {reply}',
                  flush=True)
            for problem in problems:
                print(f'       {problem}')
            if arguments.verbose or problems:
                for message in messages[1:]:
                    if isinstance(message, ToolMessage):
                        print(f'       = {message.text}')
                    elif isinstance(message, HumanMessage):
                        print(f'       > {message.text}')
                    for call in getattr(message, 'tool_calls', []):
                        print(f'       {call["name"]}({call["args"]}) {message.text}')
    times = sorted(times.times)
    print(f'{passed} of {total} passed. Model requests: median {times[len(times) // 2]:.2f} s, '
          f'slowest {times[-1]:.2f} s')
    connector.shutdown()
    executor.shutdown()
    sys.exit(passed != total)


if __name__ == '__main__':
    main()
