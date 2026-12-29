"""Knowledge file and task memory, without ROS nodes."""

import math
import re
from pathlib import Path

import pytest

from arips_rai.knowledge import KnowledgeBook
from arips_rai.task_memory import TaskMemory

FILE = Path(__file__).parents[1] / 'config' / 'knowledge.yaml'


@pytest.fixture
def book():
    return KnowledgeBook(FILE)


def test_names_in_both_languages(book):
    for name in ['green cube', 'Grüner Würfel', ' GRUENER  wuerfel']:
        assert book.find_object(name).prompt == 'green cube'
    assert book.find_object('tape') is None
    assert book.find_furniture('Tisch') is book.find_object('screwdriver').furniture


def test_place_by_furniture_or_location(book):
    assert book.find_place('office') is book.find_place('table')
    assert book.find_place('hallway') is None
    assert book.find_place('table').center == pytest.approx((-0.075, -1.024))


def test_description_has_no_coordinates(book):
    text = book.describe()
    assert '- green cube (also: grüner würfel), on the table' in text
    assert not re.search(r'\d', text)


@pytest.mark.parametrize('text', [
    'objects: [{names: [cup], furniture: shelf}]', 'furniture: [{names: [table]}]', 'a: [', '- 1'])
def test_broken_file_is_a_value_error(tmp_path, text):
    path = tmp_path / 'knowledge.yaml'
    path.write_text(text)
    with pytest.raises(ValueError):
        KnowledgeBook(path)


def test_empty_file(tmp_path):
    path = tmp_path / 'knowledge.yaml'
    path.write_text('')
    assert KnowledgeBook(path).describe() == 'Known furniture: []\nKnown objects: []'


def test_places_keep_labels_and_the_start():
    memory = TaskMemory()
    memory.start_command('go', (0.0, 0.0, 0.0), 'office')
    start = memory.command.start
    for i in range(1, 15):
        memory.save_place((float(i), 0.0, 0.0), 'between', 'before a drive')
    assert memory.find_place('p1') is start
    assert memory.find_place('P2') is None
    assert memory.find_place('P15').pose[0] == 14.0
    assert memory.describe_places().count('\n') == memory.max_places
    # No longer the start: forgotten like the others
    memory.start_command('next', (20.0, 0.0, 0.0), 'hallway')
    memory.save_place((21.0, 0.0, 0.0), 'between', 'before a drive')
    assert memory.find_place('P1') is None


def test_same_pose_is_not_saved_again():
    memory = TaskMemory()
    first = memory.save_place((0.0, 0.0, math.pi - 0.05), 'office', 'a')
    assert memory.save_place((0.1, 0.1, -math.pi + 0.05), 'office', 'b') is first
    assert memory.save_place((0.1, 0.1, 0.0), 'office', 'turned') is not first
    # Two places with this name now: the name alone is ambiguous
    assert memory.find_place('office') is None


def test_description_without_coordinates_and_stable():
    memory = TaskMemory()
    memory.start_command('fetch', (1.234, 2.345, 0.5), 'office')
    memory.see('green cube', (0.123, 0.456, 0.789))
    text = memory.describe()
    assert not re.search(r'\d\.\d', text)
    assert 'P1: office, start of the command "fetch"' in text and 'green cube' in text
    assert memory.describe() == text
    memory.command.picks = 2
    memory.start_command('next', (1.234, 2.345, 0.5), 'office')
    assert memory.command.picks == 0 and memory.command.start.label == 'P1'
    assert memory.seen_at('Green Cube') == (0.123, 0.456, 0.789)
