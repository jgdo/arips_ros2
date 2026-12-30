"""The ARIPS agent: RAI's ReAct agent with the tools of this package. Used by both UIs."""

import argparse
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import rclpy
from ament_index_python.packages import get_package_share_directory
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableConfig
from rai import get_llm_model
from rai.agents.langchain.core import create_react_runnable
from rai.communication.ros2 import ROS2Connector
from rclpy.signals import SignalHandlerOptions
from std_srvs.srv import Trigger

from arips_rai.fetching import Fetching, language_of
from arips_rai.knowledge import KnowledgeBook
from arips_rai.locations import LocationBook
from arips_rai.navigation import Navigator
from arips_rai.object_tools import OBJECT_TOOLS, LookTool
from arips_rai.skills import SkillClient
from arips_rai.task_memory import TaskMemory
from arips_rai.tools import GetRobotLocationTool, ListLocationsTool, NavigateToLocationTool
from arips_rai.vision import Cameras, Vision, VisionLog, VisionModel

STOP_SERVICE = '/arips_rai/stop'
VISION_LOG = '~/.ros/arips_rai_images'

SYSTEM_PROMPT = """You control ARIPS, a wheeled robot in an indoor environment.
Your only abilities are your tools: listing locations, telling where the robot is, and driving \
to a named location.

{locations}

Rules:
- When the user wants the robot to go to a known location, even if only its name is given, your \
answer must be a navigate_to_location call without any text. Never announce a drive: text alone \
does not move the robot.
- Never say the robot drove, drives or arrived unless a tool result of this command says so. \
Drive again even if the robot was sent there before.
- For several destinations, call navigate_to_location once per destination, in the requested \
order, and wait for each result before the next call.
- If a drive fails or is stopped, do not try again and do not drive to the remaining \
destinations. Tell the user the reason.
- If the place is not a known location, do not drive. Say that you do not know it and name the \
known locations.
- If the list of known locations is empty, write it as [] and tell the user why it is empty. \
Never write a placeholder instead of real names.
- To tell where the robot is, call get_robot_location first.
- If the request needs an ability you do not have, say so.
- Write text answers in the language of the last user message (English question, English \
answer), in one or two short sentences without formatting."""


OBJECT_ABILITIES = """Your only abilities are your tools: listing locations, telling where the \
robot is, driving to a named location, and fetching objects one at a time: finding an object on \
known furniture, picking it up with the claw, driving with it and opening the claw."""

OBJECT_RULES = """{knowledge}

Fetching objects, only if the user wants an object picked up or brought:
- The usual steps to pick up an object are drive_to_viewpoint, tilt_kinect to the table, \
detect_object, dock_at_object and pick_object. Every step is a tool call without any text. \
Start at once, even if the robot is in another room.
- If the object is not found, search again from another viewpoint. If picking fails, pick again. \
Every result says whether attempts are left.
- After picking, do what is left of the request. To bring, fetch or get an object: drive_back, \
then open_claw. To take it to a named location: navigate_to_location at once, without \
drive_back. If it was only to be picked up: stay at the table, keep it in the claw and tell the \
user.
- If you give up on an object, use drive_back to return to where the command started, then tell \
the user what failed.
- If the user wants an unknown object picked up or brought and says on which furniture it is, \
search there. Without that, do not search: say that you do not know where the object is.
- People can move objects. If the user wants an object that was fetched before, fetch it again.
- If a result says that the user stopped the robot or that something is not running, call no \
more tools. Tell the user the reason.
- Say that an object was found, picked up, brought or lost only if a tool result says so."""

LOOK_RULES = """

Questions about what there is to see, such as "what is on the table?":
- Answer them with look. Do not use detect_object and do not pick anything up.
- For a question about furniture, call drive_to_viewpoint for "objects" on it, then tilt_kinect \
to the table, then look, and tell the user what look says.
- Do not use look to check a step that succeeded."""

STATE = """

Current state:
{memory}"""

# Without this, the model answered a repeated command with the failure of the last one
NEW_COMMAND = """
Nothing has been done for this command yet. If the same failed in an earlier command, try it \
again with the tools."""


def object_prompt(vision: bool = False) -> str:
    """The navigation prompt, extended by the object tools and, with vision, by look. The changing part is at the end.

    The rules for driving stay behind those for objects: the other way round, the model applied
    the retries for objects to failed drives.
    """
    head, rules = SYSTEM_PROMPT.split('{locations}\n\n')
    start = head.index('Your only abilities')
    abilities, objects = OBJECT_ABILITIES, OBJECT_RULES
    if vision:
        abilities = abilities.replace(
            'and fetching', 'asking about the images of its cameras, and fetching')
        objects += LOOK_RULES
    return (f'{head[:start]}{abilities}\n\n{{locations}}\n\n{objects}\n\n'
            f'{rules}{STATE}')


class CurrentPromptModel:
    """Language model that gets a fresh system prompt with every request.

    The task memory changes with every tool call. RAI sets the prompt only once per command.
    """

    def __init__(self, model, prompt: Callable[[], str]):
        self._model = model
        self._prompt = prompt

    def bind_tools(self, tools) -> 'CurrentPromptModel':
        return CurrentPromptModel(self._model.bind_tools(tools), self._prompt)

    def invoke(self, messages: list[BaseMessage], config: RunnableConfig | None = None):
        repeated = sum(isinstance(message, HumanMessage) for message in messages) > 1
        new = NEW_COMMAND if repeated and isinstance(messages[-1], HumanMessage) else ''
        messages[0] = SystemMessage(self._prompt() + new)
        return self._model.invoke(messages, config=config)


def trim_history(messages: list[BaseMessage], max_turns: int, max_chars: int = 0) -> None:
    """Keep the system prompt and the last user turns. Changes the list in place.

    max_chars: also drop older turns until the text is shorter. The last turn always stays.
    """
    turns = [i for i, message in enumerate(messages) if isinstance(message, HumanMessage)]
    if max_chars:
        sizes = [len(str(message.content)) + len(str(getattr(message, 'tool_calls', '')))
                 for message in messages]
        while max_turns > 1 and len(turns) > 1 and sum(sizes[turns[-max_turns:][0]:]) > max_chars:
            max_turns = min(max_turns, len(turns)) - 1
    if len(turns) > max_turns:
        messages[:turns[-max_turns]] = [
            message for message in messages[:1] if isinstance(message, SystemMessage)]


def language_changed(messages: list[BaseMessage]) -> bool:
    """Whether the user has switched the language. The model otherwise goes on in the old one, even
    if the prompt names the new one. What matters of earlier commands is in the task memory."""
    languages = [language_of(message.text) for message in messages
                 if isinstance(message, HumanMessage)][-2:]
    return len(languages) == 2 and all(languages) and languages[0] != languages[1]


class AripsAgent(Runnable):
    """Runs one user command. The message list is extended in place, as in RAI's agents."""

    max_steps = 30
    max_steps_fetching = 80     # one tool call takes two steps
    max_turns = 8
    max_chars_fetching = 24000  # about half of the context

    def __init__(self, graph: Runnable, prompt: Callable[[], str], navigator: Navigator,
                 fetching: Fetching | None = None):
        self._graph = graph
        self._prompt = prompt
        self.navigator = navigator
        self.fetching = fetching

    def stop(self) -> None:
        """Stop the robot and the current command. Does not block."""
        self.navigator.stop()  # and the skills, they are in the same group

    def invoke(self, input: dict[str, Any], config: RunnableConfig | None = None, **kwargs):
        self.navigator.start_run()
        messages = input['messages']
        if self.fetching:
            # After dropping an object, the model otherwise declined to fetch it again, because it
            # had said that the object lies on the robot
            if language_changed(messages) or self.fetching.memory.command.dropped:
                trim_history(messages, 1)
            trim_history(messages, self.max_turns, self.max_chars_fetching)
            self.fetching.start_command(messages[-1].text)
        else:
            trim_history(messages, self.max_turns)
        # Always the current locations: they can change while the agent runs
        prompt = SystemMessage(self._prompt())
        if messages and isinstance(messages[0], SystemMessage):
            messages[0] = prompt
        else:
            messages.insert(0, prompt)
        steps = self.max_steps_fetching if self.fetching else self.max_steps
        return self._graph.invoke(input, {**(config or {}), 'recursion_limit': steps}, **kwargs)


def parse_arguments() -> argparse.Namespace:
    """Command line of both UIs."""
    def boolean(text: str) -> bool:
        return text.lower() == 'true'

    parser = argparse.ArgumentParser()
    parser.add_argument('--use-sim-time', type=boolean, default=False)
    parser.add_argument('--object-skills', type=boolean, default=True)
    parser.add_argument('--knowledge-file', default='')
    parser.add_argument('--vision', type=boolean, default=True)
    parser.add_argument('--vision-log', default=VISION_LOG)
    return parser.parse_args()


def create_connector(node_name: str, use_sim_time: bool) -> ROS2Connector:
    """Create the ROS node of the agent. Raise RuntimeError if another agent is running."""
    if not rclpy.ok():
        # Streamlit does not run this in the main thread, which signal handlers require.
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    connector = ROS2Connector(
        node_name=node_name, executor_type='multi_threaded', use_sim_time=use_sim_time)
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if STOP_SERVICE in dict(connector.node.get_service_names_and_types()):
            connector.shutdown()
            raise RuntimeError(
                'Another ARIPS agent is already running. Only one may control the robot.')
        time.sleep(0.2)
    return connector


def create_vision(connector: ROS2Connector, log_folder: str = VISION_LOG) -> Vision:
    """Questions about the camera images, answered by the same language model server."""
    config_path = Path(get_package_share_directory('arips_rai')) / 'config' / 'config.toml'
    config = tomllib.loads(config_path.read_text())['openai']
    return Vision(connector.node, VisionModel(config['base_url'], config['complex_model']),
                  Cameras(connector.node), VisionLog(Path(log_folder)) if log_folder else None)


def create_agent(connector: ROS2Connector, object_skills: bool = True, knowledge_file: str = '',
                 vision: Vision | None = None, **llm_options) -> AripsAgent:
    """Create the agent. Without object_skills it can only drive to named locations, and vision
    is not used."""
    node = connector.node
    share = Path(get_package_share_directory('arips_rai'))
    book = LocationBook(node)
    navigator = Navigator(node)
    fetching = None
    if object_skills:
        knowledge = KnowledgeBook(knowledge_file or share / 'config' / 'knowledge.yaml')
        fetching = Fetching(connector, book, knowledge, TaskMemory(), navigator,
                            SkillClient(node, navigator.group), vision)

    def handle_stop(request, response):
        navigator.stop()
        node.get_logger().info('Stop requested')
        response.success = True
        response.message = 'Stopping'
        return response

    node.create_service(Trigger, STOP_SERVICE, handle_stop)

    # One tool call per answer: otherwise the model would request the second drive before it
    # knows whether the first one succeeded.
    options = {'temperature': 0.0, 'streaming': True, 'api_key': 'local',
               'model_kwargs': {'parallel_tool_calls': False}, **llm_options}
    llm = get_llm_model(
        'complex_model', config_path=str(share / 'config' / 'config.toml'), **options)
    tools = [
        ListLocationsTool(connector=connector, book=book),
        GetRobotLocationTool(connector=connector, book=book),
        NavigateToLocationTool(
            connector=connector, book=book, navigator=navigator, fetching=fetching),
    ]
    if fetching:
        template = object_prompt(vision is not None)

        def prompt() -> str:
            return template.format(locations=book.describe(), knowledge=knowledge.describe(),
                                   memory=fetching.describe_state())

        llm = CurrentPromptModel(llm, prompt)
        tools += [tool(connector=connector, fetching=fetching) for tool in OBJECT_TOOLS]
        if vision:
            tools.append(LookTool(connector=connector, fetching=fetching))
    else:
        def prompt() -> str:
            return SYSTEM_PROMPT.format(locations=book.describe())
    return AripsAgent(create_react_runnable(llm=llm, tools=tools), prompt, navigator, fetching)
