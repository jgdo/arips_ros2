"""The ARIPS agent with a ROS text interface, used by the web dashboard.

/arips_rai/user_text  std_msgs/String  in   command of the user
/arips_rai/reply      std_msgs/String  out  answer of the agent
/arips_rai/status     std_msgs/String  out  'ready' or what the agent is doing, every second
/arips_rai/stop       std_srvs/Trigger      stop the robot and the current command
"""

import queue

import rclpy
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage
from openai import APIConnectionError
from std_msgs.msg import String

from arips_rai.agent import (
    AripsAgent, create_agent, create_connector, create_vision, parse_arguments)

STOP_WORDS = {'stop', 'stopp', 'halt', 'anhalten'}


class TextInterface(BaseCallbackHandler):
    def __init__(self, node, agent: AripsAgent):
        self._node = node
        self._agent = agent
        self._messages = []
        self._commands = queue.Queue(maxsize=1)
        self._status = 'ready'
        self._reply_pub = node.create_publisher(String, '/arips_rai/reply', 10)
        self._status_pub = node.create_publisher(String, '/arips_rai/status', 10)
        node.create_subscription(String, '/arips_rai/user_text', self._on_text, 10)
        node.create_timer(1.0, self._publish_status)

    def _on_text(self, msg: String) -> None:
        text = msg.data.strip()
        if text.casefold().rstrip('!. ') in STOP_WORDS:
            self._agent.stop()
            self._reply('Stopping.')
        elif text and self._status != 'ready':
            self._reply('I am still busy with the last command. Stop it first.')
        elif text:
            self._set_status('thinking')
            self._commands.put(text)

    def run_next(self, timeout: float) -> None:
        """Run the next command, if there is one, in the calling thread."""
        try:
            text = self._commands.get(timeout=timeout)
        except queue.Empty:
            return
        self._messages.append(HumanMessage(content=text))
        try:
            self._agent.invoke({'messages': self._messages}, {'callbacks': [self]})
            last = self._messages[-1]
            reply = last.text if isinstance(last, AIMessage) else ''
            self._reply(reply.strip() or 'I have no answer to that.')
        except APIConnectionError:
            self._reply('The language model server is not reachable.')
        except Exception as error:  # keep the node alive for the next command
            self._node.get_logger().error(f'Command failed: {error!r}')
            self._reply(f'The command failed: {error}')
        finally:
            self._set_status('ready')

    def on_tool_start(self, serialized, input_str, *, inputs=None, **kwargs) -> None:
        values = ', '.join(str(value) for value in (inputs or {}).values())
        self._set_status(f'{serialized["name"]}({values})')
        self._node.get_logger().info(f'Tool call: {self._status}')

    def on_tool_end(self, output, **kwargs) -> None:
        self._node.get_logger().info(f'Tool result: {getattr(output, "content", output)}')
        self._set_status('thinking')

    def _reply(self, text: str) -> None:
        self._reply_pub.publish(String(data=text))

    def _set_status(self, status: str) -> None:
        self._status = status
        self._publish_status()

    def _publish_status(self) -> None:
        self._status_pub.publish(String(data=self._status))


def main():
    arguments = parse_arguments()

    rclpy.init()
    # The connector spins the node in its own thread.
    connector = create_connector('arips_rai_agent', arguments.use_sim_time)
    vision = create_vision(connector, arguments.vision_log) if arguments.vision else None
    interface = TextInterface(connector.node, create_agent(
        connector, arguments.object_skills, arguments.knowledge_file, vision))
    connector.node.get_logger().info('ARIPS agent ready')
    try:
        while rclpy.ok():
            interface.run_next(timeout=0.5)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
