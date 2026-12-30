"""Measure how well the language model answers the questions of vision.py. Not a pytest test.

Needs a running llama-server with its vision file. The images are from the simulation; their
labels are in vision_images/labels.yaml. The images with "held_back: true" are not used for tuning
the questions, their result counts.
"""

import argparse
import time
import tomllib
from collections import defaultdict
from pathlib import Path

import yaml

from arips_rai.vision import AUTOMATIC, QUESTIONS, VisionError, VisionModel

FOLDER = Path(__file__).parent / 'vision_images'
RELIABLE = 0.9


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verbose', action='store_true', help='print every answer')
    arguments = parser.parse_args()
    config = tomllib.loads(
        (Path(__file__).parents[1] / 'config' / 'config.toml').read_text())['openai']
    model = VisionModel(config['base_url'], config['complex_model'], timeout=30.0)
    model.ask((FOLDER / 'warm_up.jpg').read_bytes(), 'What is this?')
    cases = yaml.safe_load((FOLDER / 'labels.yaml').read_text())
    results = defaultdict(list)     # (check, held back) -> [(truth, answer, seconds)]
    for case in cases:
        name, thing, truth = case['check'], case['object'], case['truth']
        start = time.monotonic()
        try:
            answer = model.ask((FOLDER / case['image']).read_bytes(),
                               QUESTIONS[name][1].format(object=thing))
            verdict, seen = answer.verdict, answer.seen
        except VisionError as error:
            verdict, seen = 'error', str(error)
        results[name, case.get('held_back', False)].append(
            (truth, verdict, time.monotonic() - start))
        if arguments.verbose or verdict != truth:
            print(f'{"ok  " if verdict == truth else "FAIL"} {name} {case["image"]} "{thing}": '
                  f'{verdict}, expected {truth} ({case.get("note", "")}) | {seen}', flush=True)
    print('\n"wrong no" would raise a false alarm, "wrong yes" miss a problem.\n'
          f'{"check":10}{"images":>12}{"correct":>12}{"wrong no":>10}{"wrong yes":>11}'
          f'{"unclear":>9}{"median":>9}')
    for name in QUESTIONS:
        for held_back in (False, True):
            rows = results[name, held_back]
            if not rows:
                continue
            correct = sum(truth == verdict for truth, verdict, _ in rows)
            wrong = {answer: sum(truth != verdict == answer for truth, verdict, _ in rows)
                     for answer in ('no', 'yes')}
            unclear = sum(verdict in ('unclear', 'error') for _, verdict, _ in rows)
            seconds = sorted(row[2] for row in rows)[len(rows) // 2]
            print(f'{name:10}{"held back" if held_back else "tuning":>12}'
                  f'{correct:6d} of {len(rows):2d}{wrong["no"]:10d}{wrong["yes"]:11d}'
                  f'{unclear:9d}{seconds:7.2f} s')
            if held_back and (correct / len(rows) >= RELIABLE) != (name in AUTOMATIC):
                print(f'          -> check AUTOMATIC in vision.py: {correct / len(rows):.0%}')


if __name__ == '__main__':
    main()
