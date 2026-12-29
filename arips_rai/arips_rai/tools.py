"""Tools of the language model. It works with location names only, never with coordinates."""

import math
from typing import Type

from pydantic import BaseModel, ConfigDict, Field
from rai.tools.ros2.base import BaseROS2Tool

from arips_rai.fetching import Fetching
from arips_rai.locations import LocationBook
from arips_rai.navigation import Navigator


class NoInput(BaseModel):
    pass


class ListLocationsTool(BaseROS2Tool):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = 'list_locations'
    description: str = 'List all named locations the robot can drive to, with their aliases.'
    args_schema: Type[NoInput] = NoInput
    book: LocationBook

    def _run(self) -> str:
        return self.book.describe()


class GetRobotLocationTool(BaseROS2Tool):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = 'get_robot_location'
    description: str = 'Tell which named location the robot is at or nearest to right now.'
    args_schema: Type[NoInput] = NoInput
    book: LocationBook
    at_distance: float = 0.3

    def _run(self) -> str:
        locations = self.book.locations
        if not locations:
            return self.book.describe()
        robot = self.connector.get_transform('map', 'arips_wheel_center').transform.translation
        distance, nearest = min(
            ((math.hypot(loc.position.x - robot.x, loc.position.y - robot.y), loc)
             for loc in locations), key=lambda item: item[0])
        if distance <= self.at_distance:
            return f'The robot is at {nearest.names[0]}.'
        return (f'The robot is not at a named location. The nearest one is {nearest.names[0]}, '
                f'{distance:.1f} m away in a straight line.')


class NavigateToLocationInput(BaseModel):
    location: str = Field(description='Name or alias of a known location')


class NavigateToLocationTool(BaseROS2Tool):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = 'navigate_to_location'
    description: str = (
        'Drive the robot to a named location. Returns when the robot has arrived or the drive '
        'has failed. Doors on the way are opened automatically.')
    args_schema: Type[NavigateToLocationInput] = NavigateToLocationInput
    book: LocationBook
    navigator: Navigator
    fetching: Fetching | None = None  # set: the arm is folded before the drive

    def _run(self, location: str) -> str:
        target = self.book.find(location)
        if target is None:
            return (f"The robot did not move: there is no location '{location}'. "
                    + self.book.describe())
        name = target.names[0]
        if self.fetching:
            pose = target.position.x, target.position.y, math.radians(target.yaw_deg)
            return self.fetching.drive(pose, name)
        arrived, reason = self.navigator.drive_to(target)
        if arrived:
            return f'The robot arrived at {name}.'
        return f'The robot did not reach {name}: {reason}.'
