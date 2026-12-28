"""The ARIPS agent: RAI's ReAct agent with the tools of this package. Used by both UIs."""

import time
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

from arips_rai.locations import LocationBook
from arips_rai.navigation import Navigator
from arips_rai.tools import GetRobotLocationTool, ListLocationsTool, NavigateToLocationTool

STOP_SERVICE = '/arips_rai/stop'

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


def trim_history(messages: list[BaseMessage], max_turns: int) -> None:
    """Keep the system prompt and the last user turns. Changes the list in place."""
    turns = [i for i, message in enumerate(messages) if isinstance(message, HumanMessage)]
    if len(turns) > max_turns:
        messages[:turns[-max_turns]] = [
            message for message in messages[:1] if isinstance(message, SystemMessage)]


class AripsAgent(Runnable):
    """Runs one user command. The message list is extended in place, as in RAI's agents."""

    max_steps = 30
    max_turns = 8

    def __init__(self, graph: Runnable, book: LocationBook, navigator: Navigator):
        self._graph = graph
        self._book = book
        self.navigator = navigator

    def invoke(self, input: dict[str, Any], config: RunnableConfig | None = None, **kwargs):
        self.navigator.start_run()
        messages = input['messages']
        trim_history(messages, self.max_turns)
        # Always the current locations: they can change while the agent runs
        prompt = SystemMessage(SYSTEM_PROMPT.format(locations=self._book.describe()))
        if messages and isinstance(messages[0], SystemMessage):
            messages[0] = prompt
        else:
            messages.insert(0, prompt)
        config = {**(config or {}), 'recursion_limit': self.max_steps}
        return self._graph.invoke(input, config, **kwargs)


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


def create_agent(connector: ROS2Connector, **llm_options) -> AripsAgent:
    node = connector.node
    book = LocationBook(node)
    navigator = Navigator(node)

    def handle_stop(request, response):
        navigator.stop()
        node.get_logger().info('Stop requested')
        response.success = True
        response.message = 'Stopping'
        return response

    node.create_service(Trigger, STOP_SERVICE, handle_stop)

    config = Path(get_package_share_directory('arips_rai')) / 'config' / 'config.toml'
    # One tool call per answer: otherwise the model would request the second drive before it
    # knows whether the first one succeeded.
    options = {'temperature': 0.0, 'streaming': True, 'api_key': 'local',
               'model_kwargs': {'parallel_tool_calls': False}, **llm_options}
    llm = get_llm_model('complex_model', config_path=str(config), **options)
    graph = create_react_runnable(
        llm=llm,
        tools=[
            ListLocationsTool(connector=connector, book=book),
            GetRobotLocationTool(connector=connector, book=book),
            NavigateToLocationTool(connector=connector, book=book, navigator=navigator),
        ],
    )
    return AripsAgent(graph, book, navigator)
