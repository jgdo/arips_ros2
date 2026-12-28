# Language agent

- [arips_rai](../../arips_rai/README.md) runs RAI's ReAct agent on Lyrical. RAI supports Python
  3.12 only; [the patch](../../patches/rai-0b19ba9-lyrical.patch) raises the limit, adds
  `audioop-lts` (`pydub` needs `audioop`, removed in Python 3.13) and imports
  `TopicEndpointInfo` from `rclpy.endpoint_info` (renamed from `rclpy.topic_endpoint_info`).
  With it, RAI's own tests for agents, messages, tools, types and ROS communication pass. Some
  of them need `rai_interfaces`, which the agent itself does not.
- RAI's Nav2 tools are not used: they take coordinates, the non-blocking one can return the
  result of the previous goal, and the blocking one cannot be cancelled.
- Qwen3.5-9B sometimes answers "I will drive to the kitchen" and ends there without a tool call,
  with and without streaming. In the first test, 8 of 30 commands failed this way. Three changes
  fixed it: the prompt forbids announcing a drive, it contains the current location list
  (otherwise the model also invents places), and the temperature is 0.
- `parallel_tool_calls` is off, so the model sees the result of a drive before it requests the
  next one.
- Cancelling with an empty `CancelGoal` request on `/navigate_to_pose/_action/cancel_goal` stops
  the goals of all clients, including those of an agent that has crashed.
- llama-server keeps copies of the context in system RAM. `--cache-ram` allows 8 GB by default;
  the start script turns it off and limits the context checkpoints.
