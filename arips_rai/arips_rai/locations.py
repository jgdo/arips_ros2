"""Named locations of the semantic map."""

import threading

from arips_semantic_map_msgs.msg import Location, SemanticMap
from rclpy.qos import DurabilityPolicy, QoSProfile

_UMLAUTS = str.maketrans({'ä': 'ae', 'ö': 'oe', 'ü': 'ue'})


def name_key(name: str) -> str:
    """Compare names without case, and treat 'Büro' and 'Buero' as equal."""
    return ' '.join(name.casefold().translate(_UMLAUTS).split())


class LocationBook:
    """Always holds the locations of the latest /semantic_map message."""

    def __init__(self, node):
        self._lock = threading.Lock()
        self._map: SemanticMap | None = None
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._subscription = node.create_subscription(
            SemanticMap, '/semantic_map', self.update, qos)

    def update(self, semantic_map: SemanticMap) -> None:
        with self._lock:
            self._map = semantic_map

    @property
    def received(self) -> bool:
        with self._lock:
            return self._map is not None

    @property
    def locations(self) -> list[Location]:
        with self._lock:
            return list(self._map.locations) if self._map else []

    def find(self, name: str) -> Location | None:
        for location in self.locations:
            if name_key(name) in (name_key(other) for other in location.names):
                return location
        return None

    def describe(self) -> str:
        """All locations with their aliases, for the language model."""
        if not self.received:
            return ('Known locations: []\n'
                    'No semantic map received. The semantic map server may not be running.')
        if not self.locations:
            return 'Known locations: []\nThe semantic map has no named locations.'
        lines = []
        for location in self.locations:
            main, *aliases = location.names
            lines.append(f'- {main}' + (f' (also: {", ".join(aliases)})' if aliases else ''))
        return 'Known locations:\n' + '\n'.join(lines)
