from pathlib import Path
from typing import List, Optional, Tuple
from copy import deepcopy
import arips_semantic_map_msgs.msg as smm
import yaml
import math
from rosidl_runtime_py.convert import message_to_yaml
from rosidl_runtime_py.utilities import get_message
from interactive_markers.interactive_marker_server import InteractiveMarkerServer, InteractiveMarker
from interactive_markers.menu_handler import MenuHandler
from visualization_msgs.msg import Marker, InteractiveMarkerControl, InteractiveMarkerFeedback
import geometry_msgs.msg
from rclpy.qos import QoSProfile, DurabilityPolicy
import numpy as np


MARKER_COLOR = (0.6, 0.3, 0.0, 1.0)
LOCATION_COLOR = (0.0, 0.45, 0.8, 1.0)


def _message_from_yaml(values, msg) -> None:
    """Populate a ROS 2 message from the YAML mapping used by message_to_yaml."""
    field_types = msg.get_fields_and_field_types()
    for field_name, value in values.items():
        field_type = field_types[field_name]
        if field_type.startswith('sequence<'):
            element_type = field_type[len('sequence<'):-1]
            if '/' not in element_type:  # primitive elements, e.g. strings
                setattr(msg, field_name, list(value))
                continue
            element_class = get_message(element_type)
            setattr(msg, field_name, [
                _message_from_value(element, element_class)
                for element in value
            ])
        elif hasattr(getattr(msg, field_name), 'get_fields_and_field_types'):
            _message_from_yaml(value, getattr(msg, field_name))
        else:
            setattr(msg, field_name, value)


def _message_from_value(value, message_class):
    message = message_class()
    _message_from_yaml(value, message)
    return message


def point_to_numpy(p: smm.Point2D) -> np.array:
    return np.array([p.x, p.y])


def get_door_open_extent(door: smm.Door, angle_rad=None) -> smm.Point2D:
    if angle_rad is None:
        angle_rad = math.radians(door.open_angle_deg)
    rot_matrix = np.array([[np.cos(angle_rad), -np.sin(angle_rad)], [np.sin(angle_rad), np.cos(angle_rad)]])

    pivot = point_to_numpy(door.pivot)
    extent = point_to_numpy(door.extent)

    p = rot_matrix @ (extent - pivot) + pivot
    return smm.Point2D(x=p[0], y=p[1])


def check_location_names(names: List[str], locations: List[smm.Location]) -> List[str]:
    """Return the names without surrounding spaces. Raise ValueError if they are not usable."""
    names = [name.strip() for name in names]
    if not names or not all(names):
        raise ValueError("A location needs at least one name, and no name may be empty")
    keys = [name.casefold() for name in names]
    if len(set(keys)) != len(keys):
        raise ValueError("The names of a location must differ from each other")
    for location in locations:
        for name in location.names:
            if name.casefold() in keys:
                raise ValueError(f"The name '{name}' is already used by another location")
    return names


class SemanticMap:
    def __init__(self, node):
        self.node = node
        self._map = smm.SemanticMap()
        self._map.header.frame_id = "map"
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = node.create_publisher(smm.SemanticMap, "semantic_map", qos)
        self.marker_server = InteractiveMarkerServer(node, "semantic_map_markers")
        self.menu_handler = MenuHandler()
        self.menu_handler.insert("Delete", callback=self._delete_door_callback)
        self.location_menu_handler = MenuHandler()
        self.location_menu_handler.insert("Delete", callback=self._delete_location_callback)
        self.marker_server.applyChanges()

    @property
    def map(self) -> smm.SemanticMap:
        return self._map

    @map.setter
    def map(self, new_map: smm.SemanticMap):
        if not isinstance(new_map, smm.SemanticMap):
            raise ValueError("Semantic map must be a SemanticMap")
        self._map = new_map
        self.publish_map()

    def save(self, filename: Path):
        filename = Path(filename)
        with open(filename, "w", encoding="utf-8") as file:
            file.write(message_to_yaml(self.map))

    def load(self, filename: Path):
        filename = Path(filename)
        with open(filename, "r", encoding="utf-8") as file:
            yaml_msg = yaml.safe_load(file)
            map = smm.SemanticMap()
            _message_from_yaml(yaml_msg, map)
            for index, location in enumerate(map.locations):
                location.names = check_location_names(location.names, map.locations[:index])
            self.map = map

    def add_door(self, door: smm.Door) -> str:
        if not isinstance(door, smm.Door):
            raise ValueError("Door must be a Door message")

        self.map.doors.append(deepcopy(door))
        door_name = f"door_{len(self.map.doors) - 1}"
        self.publish_map()
        return door_name

    def add_location(self, location: smm.Location):
        if not isinstance(location, smm.Location):
            raise ValueError("Location must be a Location message")
        location = deepcopy(location)
        location.names = check_location_names(location.names, self.map.locations)
        self.map.locations.append(location)
        self.publish_map()

    def publish_map(self):
        self.map_pub.publish(self.map)

        all_markers: List[Tuple] = []

        for index, door in enumerate(self.map.doors):
            all_markers.append(self._create_door_point_control(index, door.pivot, "pivot"))
            all_markers.append(self._create_door_point_control(index, door.extent, "extent"))
            all_markers.append(self._create_door_polygon(index))
        for index, location in enumerate(self.map.locations):
            all_markers.append(self._create_location_marker(index, location))

        self.marker_server.clear()
        for marker, feedback in all_markers:
            self.marker_server.insert(
                marker,
                feedback_callback=feedback,
                feedback_type=InteractiveMarkerFeedback.MOUSE_UP,
            )
            if marker.name.endswith(("_pivot", "_extent")):
                self.menu_handler.apply(self.marker_server, marker.name)
            elif marker.name.startswith("location_"):
                self.location_menu_handler.apply(self.marker_server, marker.name)
        self.marker_server.applyChanges()

    def _create_door_point_control(self, index, point, field_name):
        # create an interactive marker for our server
        int_marker = InteractiveMarker()
        int_marker.header.frame_id = "map"
        int_marker.name = f"door_{index}_{field_name}"

        int_marker.pose.position.x = point.x
        int_marker.pose.position.y = point.y
        int_marker.pose.position.z = 0.01  # to stand out in rviz
        int_marker.pose.orientation.w = 1.0
        int_marker.pose.orientation.y = 1.0

        # create a marker
        sphere = Marker()
        sphere.type = Marker.SPHERE
        sphere.scale.x = 0.1
        sphere.scale.y = 0.1
        sphere.scale.z = 0.1
        sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = MARKER_COLOR

        # create a control which will move the sphere
        move_control = InteractiveMarkerControl()
        move_control.name = "move_xy"
        move_control.interaction_mode = InteractiveMarkerControl.MOVE_PLANE
        move_control.markers.append(sphere)

        # add the control to the interactive marker
        int_marker.controls.append(move_control)

        return int_marker, self._create_door_callback(index, point)

    def _create_door_polygon(self, index):
        def to_point(p):
            return geometry_msgs.msg.Point(x=p.x, y=p.y)

        door: smm.Door = self.map.doors[index]

        # create an interactive marker for our server
        int_marker = InteractiveMarker()
        int_marker.header.frame_id = "map"
        int_marker.name = f"door_{index}_outline"

        int_marker.pose.position.z = 0.01  # to stand out in rviz

        # create a control which will move the sphere
        control = InteractiveMarkerControl()
        control.interaction_mode = InteractiveMarkerControl.NONE

        # create a marker
        line = Marker()
        line.type = Marker.LINE_STRIP
        line.scale.x = 0.03  # line width
        line.color.r, line.color.g, line.color.b, line.color.a = MARKER_COLOR
        line.points = [to_point(door.pivot), to_point(door.extent)]
        control.markers.append(line)

        line = Marker()
        line.type = Marker.LINE_STRIP
        line.scale.x = 0.01  # line width
        line.color.r, line.color.g, line.color.b, line.color.a = MARKER_COLOR

        angle_rad = math.radians(door.open_angle_deg)
        num_steps = int(abs(angle_rad) / math.radians(15))
        if num_steps:
            stepsize = angle_rad / num_steps
            line.points = [
                to_point(get_door_open_extent(door, i * stepsize))
                for i in range(num_steps + 1)
            ]
        else:
            line.points = [to_point(door.extent)]
        line.points.append(to_point(door.pivot))
        control.markers.append(line)

        # add the control to the interactive marker
        int_marker.controls.append(control)

        return int_marker, None

    def _create_location_marker(self, index: int, location: smm.Location):
        """Arrow with the main name: drag the arrow to move, the ring to turn."""
        int_marker = InteractiveMarker()
        int_marker.header.frame_id = "map"
        int_marker.name = f"location_{index}"
        int_marker.scale = 0.6
        int_marker.pose.position.x = location.position.x
        int_marker.pose.position.y = location.position.y
        int_marker.pose.position.z = 0.02
        yaw = math.radians(location.yaw_deg)
        int_marker.pose.orientation.z = math.sin(yaw / 2)
        int_marker.pose.orientation.w = math.cos(yaw / 2)

        arrow = Marker()
        arrow.type = Marker.ARROW
        arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.35, 0.06, 0.06
        arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = LOCATION_COLOR

        label = Marker()
        label.type = Marker.TEXT_VIEW_FACING
        label.text = location.names[0]
        label.scale.z = 0.18
        label.pose.position.z = 0.25
        label.color.r, label.color.g, label.color.b, label.color.a = LOCATION_COLOR

        # Controls act around their x axis. This rotation turns it to z, so both the plane
        # and the ring lie on the floor.
        move_control = InteractiveMarkerControl()
        move_control.name = "move_xy"
        move_control.orientation.w = math.sqrt(0.5)
        move_control.orientation.y = math.sqrt(0.5)
        move_control.interaction_mode = InteractiveMarkerControl.MOVE_PLANE
        move_control.always_visible = True
        move_control.markers = [arrow, label]

        turn_control = InteractiveMarkerControl()
        turn_control.name = "turn"
        turn_control.orientation = move_control.orientation
        turn_control.interaction_mode = InteractiveMarkerControl.ROTATE_AXIS

        int_marker.controls = [move_control, turn_control]
        return int_marker, lambda msg: self._location_marker_callback(msg, location)

    def _location_marker_callback(
        self, feedback: InteractiveMarkerFeedback, location: smm.Location
    ):
        if feedback.event_type != InteractiveMarkerFeedback.MOUSE_UP:
            return
        assert feedback.header.frame_id == "map"
        location.position.x = feedback.pose.position.x
        location.position.y = feedback.pose.position.y
        q = feedback.pose.orientation
        location.yaw_deg = math.degrees(math.atan2(
            2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        self.publish_map()

    def _delete_location_callback(self, feedback: InteractiveMarkerFeedback):
        index = int(feedback.marker_name.split("_")[1])
        if index >= len(self.map.locations):
            self.node.get_logger().warning(
                f"Ignoring delete request for missing location {index}.")
            return
        location = self.map.locations.pop(index)
        self.node.get_logger().info(f"Deleted location '{location.names[0]}'.")
        self.publish_map()

    def _create_door_callback(self, door_index: int, point: Optional[smm.Point2D]):
        return lambda msg: self._interactive_marker_door_callback(msg, door_index, point)

    def _delete_door_callback(self, feedback: InteractiveMarkerFeedback):
        door_index = int(feedback.marker_name.split("_")[1])
        if door_index >= len(self.map.doors):
            self.node.get_logger().warning(
                f"Ignoring delete request for missing door {door_index}."
            )
            return

        del self.map.doors[door_index]
        self.node.get_logger().info(f"Deleted door {door_index}.")
        self.publish_map()

    def _interactive_marker_door_callback(
        self, feedback: InteractiveMarkerFeedback, door_index: int, point: Optional[smm.Point2D]
    ):
        if feedback.event_type != InteractiveMarkerFeedback.MOUSE_UP:
            return

        assert feedback.header.frame_id == "map"

        print(f"------------- setting pose for door {door_index} ----------------")
        print(feedback)
        point.x = feedback.pose.position.x
        point.y = feedback.pose.position.y

        self.publish_map()
