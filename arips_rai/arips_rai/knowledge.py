"""Furniture and objects the robot knows, from a YAML file (see config/knowledge.yaml)."""

from dataclasses import dataclass
from pathlib import Path

import yaml

from arips_rai.locations import name_key


@dataclass(frozen=True)
class Furniture:
    names: tuple[str, ...]
    location: str
    min: tuple[float, float]
    max: tuple[float, float]
    height: float

    @property
    def center(self) -> tuple[float, float]:
        return (self.min[0] + self.max[0]) / 2, (self.min[1] + self.max[1]) / 2

    @property
    def corners(self) -> list[tuple[float, float]]:
        (x0, y0), (x1, y1) = self.min, self.max
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


@dataclass(frozen=True)
class KnownObject:
    names: tuple[str, ...]
    prompt: str
    furniture: Furniture
    position: tuple[float, float] | None


def _find(items, name: str):
    key = name_key(name)
    return next((item for item in items if key in map(name_key, item.names)), None)


def _names(item) -> str:
    main, *aliases = item.names
    return main + (f' (also: {", ".join(aliases)})' if aliases else '')


class KnowledgeBook:
    """Raises ValueError if the file is not usable."""

    def __init__(self, path: str | Path):
        try:
            data = yaml.safe_load(Path(path).read_text(encoding='utf-8')) or {}
            self.furniture = [
                Furniture(tuple(item['names']), item['location'],
                          tuple(map(float, item['area']['min'])),
                          tuple(map(float, item['area']['max'])), float(item['height']))
                for item in data.get('furniture') or []]
            self.objects = [self._read_object(item) for item in data.get('objects') or []]
        except (AttributeError, KeyError, TypeError, IndexError, yaml.YAMLError) as error:
            raise ValueError(f'{path} is not a valid knowledge file: {error!r}') from error

    def _read_object(self, item: dict) -> KnownObject:
        furniture = self.find_furniture(item['furniture'])
        if furniture is None:
            raise ValueError(f"'{item['names'][0]}' is on unknown furniture '{item['furniture']}'")
        position = item.get('position')
        return KnownObject(tuple(item['names']), item.get('prompt', item['names'][0]), furniture,
                           tuple(map(float, position)) if position else None)

    def find_object(self, name: str) -> KnownObject | None:
        return _find(self.objects, name)

    def find_furniture(self, name: str) -> Furniture | None:
        return _find(self.furniture, name)

    def find_place(self, name: str) -> Furniture | None:
        """Furniture by its own name, or by its location if nothing else stands there."""
        found = self.find_furniture(name)
        if found is None:
            there = [item for item in self.furniture
                     if name_key(item.location) == name_key(name)]
            found = there[0] if len(there) == 1 else None
        return found

    def describe_furniture(self) -> str:
        return ('Known furniture:\n' + '\n'.join(
            f'- {_names(item)}, in: {item.location}' for item in self.furniture)
            if self.furniture else 'Known furniture: []')

    def describe(self) -> str:
        """For the language model, without coordinates."""
        objects = ('Known objects:\n' + '\n'.join(
            f'- {_names(item)}, on the {item.furniture.names[0]}' for item in self.objects)
            if self.objects else 'Known objects: []')
        return self.describe_furniture() + '\n' + objects
