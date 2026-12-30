"""Tools of the language model for fetching objects. The work is done in fetching.py."""

from typing import Literal, Type

from pydantic import BaseModel, ConfigDict, Field
from rai.tools.ros2.base import BaseROS2Tool

from arips_rai.fetching import Fetching
from arips_rai.tools import NoInput

OBJECT = Field(description='Name of a known object, otherwise a short description in English')


class FetchingTool(BaseROS2Tool):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    args_schema: Type[BaseModel] = NoInput
    fetching: Fetching


class DriveToViewpointInput(BaseModel):
    object: str = OBJECT
    place: str = Field(
        '', description='Furniture the object is on, if the user named it. Empty for the usual '
                        'place of a known object.')


class DriveToViewpointTool(FetchingTool):
    name: str = 'drive_to_viewpoint'
    description: str = (
        'Search for an object the user asked for: drive to a pose from which the camera (Kinect) '
        'can see its usual place. '
        'Every further call for the same object chooses a different viewpoint.')
    args_schema: Type[BaseModel] = DriveToViewpointInput

    def _run(self, object: str, place: str = '') -> str:
        return self.fetching.drive_to_viewpoint(object, place)


class TiltKinectInput(BaseModel):
    view: Literal['table', 'down'] = Field(
        description="'table' to search for objects, 'down' for driving")


class TiltKinectTool(FetchingTool):
    name: str = 'tilt_kinect'
    description: str = 'Tilt the camera (Kinect). After every drive it looks straight down.'
    args_schema: Type[BaseModel] = TiltKinectInput

    def _run(self, view: str) -> str:
        return self.fetching.tilt_kinect(view)


class DetectObjectInput(BaseModel):
    object: str = OBJECT


class DetectObjectTool(FetchingTool):
    name: str = 'detect_object'
    description: str = 'Search for an object in the current camera view. Nothing moves.'
    args_schema: Type[BaseModel] = DetectObjectInput

    def _run(self, object: str) -> str:
        return self.fetching.detect(object)


class DockAtObjectTool(FetchingTool):
    name: str = 'dock_at_object'
    description: str = ('Drive to the table in front of the object that was just detected, so '
                        'that the arm reaches it.')

    def _run(self) -> str:
        return self.fetching.dock()


class PickObjectTool(FetchingTool):
    name: str = 'pick_object'
    description: str = 'Grasp and lift the object the robot is docked at.'

    def _run(self) -> str:
        return self.fetching.pick()


class DriveBackInput(BaseModel):
    place: str = Field('', description='Label of a saved place such as P2, if the user means a '
                                       'certain one. Usually empty: back to where the robot '
                                       'came from.')


class DriveBackTool(FetchingTool):
    name: str = 'drive_back'
    description: str = 'Drive back to a saved place. A held object stays in the claw.'
    args_schema: Type[BaseModel] = DriveBackInput

    def _run(self, place: str = '') -> str:
        return self.fetching.drive_back(place)


class OpenClawTool(FetchingTool):
    name: str = 'open_claw'
    description: str = (
        'Open the claw at the current place. This hands over or drops the object, so use it only '
        'where the user wants the object.')

    def _run(self) -> str:
        return self.fetching.open_claw()


class LookInput(BaseModel):
    camera: Literal['kinect', 'wrist'] = Field(
        description="'kinect' to see the surroundings, 'wrist' to see the claw")
    question: str = Field(description='One question about the image, in English')


class LookTool(FetchingTool):
    name: str = 'look'
    description: str = (
        'Ask one question about the current camera image, if the user asks what is to be seen or '
        'to find out why a step failed. Nothing moves. The answer can be wrong.')
    args_schema: Type[BaseModel] = LookInput

    def _run(self, camera: str, question: str) -> str:
        return self.fetching.look(camera, question)


OBJECT_TOOLS = [DriveToViewpointTool, TiltKinectTool, DetectObjectTool, DockAtObjectTool,
                PickObjectTool, DriveBackTool, OpenClawTool]
