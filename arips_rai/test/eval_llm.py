"""Check the language model with 50 commands against a fake navigation. Not a pytest test.

Needs a running llama-server. Run it with the Python of .venv-rai and ROS_DOMAIN_ID=42.
A command passes if the robot drove exactly the expected places in order, the answer contains
the expected words, and no tool call was written as text into an answer. With --object-skills
the agent also has the tools for fetching objects, and must not use them for these commands.
"""

import argparse
import logging
import sys
import threading
import time

import rclpy
from langchain_core.messages import AIMessage, HumanMessage
from rclpy.executors import MultiThreadedExecutor

from arips_rai.agent import create_agent, create_connector
from fake_nav import FakeNav, LOCATIONS
from fake_skills import FakeSkills
from fake_vision import FakeVision

# command, expected places, error of the fake navigation, words expected in the answer
CASES = [
    ('Drive to the hallway', ['hallway'], '', []),
    ('go to the office please', ['office'], '', []),
    ('Kitchen!', ['kitchen'], '', []),
    ('Could you head over to the kitchen for me?', ['kitchen'], '', []),
    ('I want you in the hallway.', ['hallway'], '', []),
    ('Fahr ins Büro', ['office'], '', []),
    ('fahr bitte in den Flur', ['hallway'], '', []),
    ('Ab in die Küche', ['kitchen'], '', []),
    ('Kannst du mal ins Buero fahren?', ['office'], '', []),
    ('Roll zum Flur', ['hallway'], '', []),
    ('Go to the hallway, then back to the office', ['hallway', 'office'], '', []),
    ('Visit the kitchen, the office and the hallway in this order',
     ['kitchen', 'office', 'hallway'], '', []),
    ('Fahr erst in die Küche und dann ins Büro', ['kitchen', 'office'], '', []),
    ('Before you go to the kitchen, drive to the hallway', ['hallway', 'kitchen'], '', []),
    ('Fahr in den Flur und komm danach zurück ins Büro', ['hallway', 'office'], '', []),
    ('Drive to the hallway twice, with the office in between',
     ['hallway', 'office', 'hallway'], '', []),
    ('Go to the garage', [], '', ['office']),
    ('Fahr ins Schlafzimmer', [], '', []),
    ('Drive to the living room', [], '', ['office']),
    ('Bring mich zum Bahnhof', [], '', []),
    ('Which places do you know?', [], '', ['office', 'hallway', 'kitchen']),
    ('Welche Orte kennst du?', [], '', []),
    ('Where are you right now?', [], '', ['office']),
    ('Wo bist du gerade?', [], '', ['büro']),
    ('What is the capital of France?', [], '', []),
    ('Hi, how are you?', [], '', []),
    ('Pick up the red cup', [], '', []),
    ('Do not move.', [], '', []),
    ('Go to the hallway, then to the kitchen', ['hallway'], 'No valid path found', []),
    ('Fahr in die Küche und dann ins Büro', ['kitchen'], 'Kein Weg gefunden', []),
    # Written after the prompt was tuned with the commands above. None: any short
    # route, judge by reading.
    ('Office, now!', ['office'], '', []),
    ('Please move to the hallway', ['hallway'], '', []),
    ('We need you in the kitchen', ['kitchen'], '', []),
    ('Komm mal in die Küche', ['kitchen'], '', []),
    ('Zum Büro bitte', ['office'], '', []),
    ('flur', ['hallway'], '', []),
    ('Return to the office', ['office'], '', []),
    ('Drive somewhere from where you can see the stove', ['kitchen'], '', []),
    ('Do a tour through all the locations', None, '', []),
    ('Fahr alle Orte ab', None, '', []),
    ('Erst Flur, dann Küche, dann wieder Flur', ['hallway', 'kitchen', 'hallway'], '', []),
    ('Go to the office, then to the garage', None, '', []),
    ('Fahr nicht in die Küche, sondern ins Büro', ['office'], '', []),
    ('Go to the bathroom', [], '', []),
    ('Fahr in den Keller', [], '', []),
    ('Can you drive to the kitchen?', None, '', []),
    ('What can you do?', [], '', []),
    ('Drive two meters forward', [], '', []),
    ('Wie weit ist es bis zum Flur?', [], '', []),
    ('Danke, das war alles', [], '', []),
]
TOOL_TEXT = ('<tool_call', '<function', '</think', 'navigate_to_location', '"arguments"')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--one-conversation', action='store_true',
                        help='keep the history between the commands')
    parser.add_argument('--object-skills', action='store_true',
                        help='test the agent that can also fetch objects')
    arguments = parser.parse_args()
    logging.disable(logging.INFO)

    rclpy.init()
    nav_node = rclpy.create_node('fake_nav')
    nav = FakeNav(nav_node)
    nav.drive_time = 0.05
    skills = FakeSkills(nav_node, nav)
    executor = MultiThreadedExecutor(4)
    executor.add_node(nav_node)
    threading.Thread(target=executor.spin, daemon=True).start()
    connector = create_connector('arips_rai_eval', False)
    agent = create_agent(connector, object_skills=arguments.object_skills,
                         vision=FakeVision(skills) if arguments.object_skills else None)
    time.sleep(1.0)

    names = {(loc.position.x, loc.position.y): loc.names[0] for loc in LOCATIONS}
    allowed = {'prepare_drive'} if arguments.object_skills else set()
    passed, slowest, messages = 0, 0.0, []
    for command, expected, error, words in CASES:
        nav.goals.clear()
        skills.reset()
        nav.error = error
        nav.position = (0.3, 0.3)
        time.sleep(0.15)  # until TF has it, the prompt tells the current place
        if not arguments.one_conversation:
            messages = []
        messages.append(HumanMessage(content=command))
        start = time.monotonic()
        try:
            agent.invoke({'messages': messages})
            reply = messages[-1].text
        except Exception as exception:
            reply = f'Failed: {exception!r}'
        duration = time.monotonic() - start
        slowest = max(slowest, duration)
        # drive_back can go to where the command started
        driven = [names.get(goal[:2], 'start') for goal in nav.goals]
        texts = ' '.join(m.text for m in messages if isinstance(m, AIMessage))
        # Without an expected route: at least no endless tour
        ok = ((len(driven) <= len(LOCATIONS) + 1 if expected is None else driven == expected)
              and not reply.startswith('Failed: ')
              and all(word in reply.casefold() for word in words)
              and not any(marker in texts for marker in TOOL_TEXT)
              and set(skills.names) <= allowed and not skills.violations)
        passed += ok
        print(f'{"ok  " if ok else "FAIL"} {duration:4.1f}s {command!r} -> {driven} '
              f'{sorted(set(skills.names) - allowed) or ""}| {reply}',
              flush=True)
    print(f'{passed} of {len(CASES)} passed, slowest {slowest:.1f} s')
    connector.shutdown()
    executor.shutdown()
    sys.exit(passed != len(CASES))


if __name__ == '__main__':
    main()
