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

## Fetching objects

- What must always hold is checked in [fetching.py](../../arips_rai/arips_rai/fetching.py), not
  left to the prompt: folded arm before a drive, order of the steps, attempt limits.
- The system prompt is renewed with every request, because the task memory at its end changes with
  every tool call. RAI has no hook for it; a wrapper around the model does it. The chat template
  accepts only one system message, at the start. Requests took 0.5 s in the median with a short
  conversation on a desktop GPU.
- With more tools, the model followed the driving rules less well. It retried failed drives, or
  went on to the next place. Two changes fixed this in the 50 commands: the driving rules now
  stand behind those for objects, and the result of a failed drive says that the rest is cancelled.
  One command still fails: "somewhere from where you can see the stove" is no longer understood as
  the kitchen.
- Facts and next steps in the tool results worked better than more prompt rules. Examples: the
  result of a pick repeats the user's request (otherwise every picked object was brought back),
  and "drive back" is resolved in code (the model chose the place where it already stood).
- **Several commands in one conversation** showed problems that single commands did not. They are now
  cases in [eval_fetch.py](../../arips_rai/test/eval_fetch.py):
  - After a failure, the model answered the same command again with "all attempts failed" and used no
    tool. In a conversation, the prompt now ends with the fact that nothing was done for the new
    command yet, until the first tool call. The first command of a conversation keeps the plain
    prompt: there, this sentence made the model drive for questions.
  - It kept the language of the earlier commands, also when the prompt named the new one. When the
    user switches between German and English, the earlier turns are now dropped; the task memory
    keeps what matters. The order "Answer in German" in the prompt was worse: the model then
    commented every tool call and drove detours.
  - Still open: "Hol den grünen Würfel" (without "mir") after a failed command was understood as
    picking up only.
- When the attempts were used up, the model sometimes answered at the table instead of driving back.
  Since the result names the tool ("Call drive_back now, without any text"), it drives back.
- Small changes of the prompt or of a tool description change unrelated commands ("back to the
  office" after a drive, for example). Run all evaluations after each change.
- A negated fact in a result can be read as a fact: after "It is not on the table anymore" the model
  reported that the object was put on the table. The result now says where the object lies.
- An object dropped from the folded arm landed on the robot in every simulated run (0.22 m high)
  and rode along, but the model reported it at the place where it was dropped. "On the robot or on
  the floor" in the result did not help. The result, also that of the next drive, now names the
  robot, with the German words: without them, the model said "auf dem Boden" or "auf dem Tisch".
- "Nimm den grünen Würfel und fahr damit in den Flur" sometimes ended with an opened claw (3 of 7
  attempts, but 0 of 6 in another series), although nobody had asked for it. Since the result of the
  drive says that the claw still holds the object and repeats the request, it did not happen again.
  "Open it only if the user asked for that" was too strict there: "bring it to the kitchen" then
  ended with the object in the claw.
- After several commands in one conversation, the model once drove back with the cube and only
  announced that it was ready to bring it. Fake skills had not shown this. The result of `drive_back`
  therefore tells the same as that of a drive to a named location.
- In Gazebo, the model declined to fetch an object again that it had dropped, because its last answer
  said that the object lies on the robot. A sentence in the prompt did not help. The earlier turns are
  now dropped after a command that dropped an object, as after a change of the language.
- The memory of what the claw holds is compared with the claw only before and after a drive and when
  the claw opens. If somebody else opens the claw, the agent still says that it holds the object.
- A pick that was stopped can leave the object in the claw. The next search asks for it first
  (`prepare_drive`); otherwise the robot would look on the table for what it holds.
- The model picked again although the result said that the object had fallen. Code now refuses this
  until the object is detected again.
- Asked for a tour of all places, the model once went round until the step limit. The prompt now
  lists the places reached in the command, and the number of drives is limited.
- The evaluation with fake skills measures the decisions of the model, not grasping.
- An answer of an action server can get lost although the server is there, for example after it was
  restarted on a busy computer. The agent then waited forever, also after a stop.
  [actions.py](../../arips_rai/arips_rai/actions.py) gives up after 60 s without an answer to a goal
  or a stop, and cancels the goal.
- A `CancelGoal` request without a goal id that arrives late cancels the first goal of the next
  command. `ActionGroup.start_run()` therefore waits for the answers to an earlier stop.
- In YAML 1.1 (PyYAML) the key `on:` is read as `True`. The knowledge file uses `furniture:`.

## Camera images

- An image question is a request of its own ([vision.py](../../arips_rai/arips_rai/vision.py)); only
  the text of the answer enters the conversation. RAI would add an image as a user message, which
  `trim_history` counts as a command.
- llama-server divides `--ctx-size` by the number of slots, so the start script multiplies it: each
  slot has the full context. Image questions name the last slot (`id_slot`). Without it, the server
  can choose the slot of the conversation, which then has to be read again.
- **Wording matters more than expected.** Tested with images from the simulation:
  - The model sometimes answered with the text of the question, or in another language. "Always write
    English" and a minimum length of the sentence helped.
  - "Is a green cube held between the fingertips?" got a wrong "yes" for some empty claws. The
    question now is whether an object fills the space between the fingers *or the background is
    visible there*. It tells whether something is held, not what: with the cube in the claw, the
    question for the screwdriver also got "yes".
  - The sentence comes before the verdict in the JSON answer, so that the model describes first.
  - With the choice "not a yes/no question", the model chose "unclear" for nearly everything. Code now
    decides from the question whether a verdict is asked for.
- **A small object must be enlarged.** At 1 m, the 4 cm cube is 14 pixels wide. An outline drawn on
  its contour hid it, and the model could not name it in the whole image. The detection now leaves a
  gap between object and outline, and the question gets an enlarged square around it.
- "Is the thing with an outline a screwdriver?" was too strict: the model compared details and denied
  7 of 29 correct outlines, although all 10 held-back images had passed. A live run showed it. The
  question now is "could it be ..., no only if it is clearly something else". Ten images are too few
  to trust a check.
- **Reliability in the simulation** ([eval_vision.py](../../arips_rai/test/eval_vision.py), 81 questions).
  All four checks reach 90 % with images not used for tuning, so all run on their own. One answer
  takes 0.6 to 0.9 s.

  | Check | Tuning | Held back | Errors |
  |---|---|---|---|
  | `visible` | 6 of 6 | 10 of 10 | |
  | `outlined` | 14 of 14 | 16 of 16 | |
  | `in_claw` | 8 of 10 | 9 of 10 | wrong "yes": an object behind or below the empty claw |
  | `lost` | 5 of 5 | 9 of 10 | wrong "no": a screwdriver on the robot |

  Larger sets of similar images, not in the repository: `outlined` 31 of 32 held back (each image
  asked for both objects), `lost` 43 of 44 held back, `in_claw` no error in 125. The errors change
  with small differences of the image: a stronger JPEG compression is enough to flip a hard case.

  Together, `in_claw` was right in 17 of 20 hard images. It still runs on its own, because its errors
  are harmless: all were a wrong "yes". After a pick it is asked only if the claw joint already says
  that something is held, and before opening the claw a "yes" is not reported at all, so it cannot
  hide a loss that the joint notices. Do not use it where the joint has not decided first.
  Check real camera images separately before relying on any of this.

Not built: the model could choose the viewpoint. The code knows only geometry and cannot conclude
that another object hides the target. First step: the model passes a wish such as side or distance,
and the code finds a safe pose for it. Second step: the model proposes a pose from the map, and the
code checks footprint and line of sight. Compare both on the same maps before using them.
