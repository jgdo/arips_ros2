# arips_rai

Drives ARIPS to named locations ("Fahr erst in den Flur und dann ins Büro") and fetches objects
("Bring me the green cube from the table") by text command.
A [RAI](https://github.com/RobotecAI/rai) agent with a local Qwen3.5-9B picks the location by
name. The pose comes from the [semantic map](../arips_semantic_map), and Nav2 drives, including
opening doors. For objects, the model calls the skills of
[object_grasping](../object_grasping) one by one. It never sees or sets coordinates.

## Use

```bash
# Chat page on http://127.0.0.1:8501
ros2 launch arips_rai arips_rai.launch.py
# Chat panel of the ARIPS dashboard
ros2 launch arips_rai arips_rai.launch.py ui:=ros
```

If the chat ends at once with "Port 8501 is not available", another program uses the port. Choose
a different one with `port:=8511`. In a VS Code dev container this can be VS Code itself: it keeps
forwarding the port of an earlier run until that is removed in its *Ports* view.

The simulation's `arips_gazebo startup.launch.py` already starts the agent with `ui:=ros`
(`rai:=false` leaves it out), so do not launch it a second time there. Launched on its own in the
simulation, add `use_sim_time:=true`. With `start_llm:=false` an already running
`scripts/start_llm_server.sh` is used, so the agent can be restarted without loading the model.

**Objects** need the object skill server. Without it the robot does not drive at all, because the
arm is folded before every drive; the answer then names the start command:

```bash
ros2 launch object_grasping object_skills.launch.py                 # robot
ros2 launch arips_gazebo grasping.launch.py skills:=true            # simulation
```

`object_skills:=false` starts the agent with the tools for driving only, without the skill server.

**Stop:** the *Stop driving* button of the dashboard works with both UIs. It calls
`/arips_rai/stop` (`std_srvs/Trigger`), which cancels all `/navigate_to_pose` and
`/object_skills/...` goals without asking the language model, and blocks further motions of the
current command. In the dashboard, "stop" can also be typed. Ending the agent does **not** stop a
drive or skill in progress.

Only one UI can run at a time; a second agent refuses to start.

| Interface of `ui:=ros` | Type | |
|---|---|---|
| `/arips_rai/user_text` | `std_msgs/String` | command |
| `/arips_rai/reply` | `std_msgs/String` | answer |
| `/arips_rai/status` | `std_msgs/String` | `ready` or the current tool call, every second |

Tool calls and their results are written to the log.

## Named locations

Add them with *Add location* in the semantic map panel of RViz: click and drag to set position
and heading, then enter the names, separated by commas. The first is the main name, the others
are aliases. Drag the marker to change a location, right-click it to delete it. The agent uses
changes at once.

*Save locally* writes the map on the computer running RViz. Save to
`arips_semantic_map/maps/map_lu.yaml` in the source folder, then deploy and rebuild, to keep it.
*Load on robot* opens a file on the computer running the semantic map server.

## Objects and furniture

They are listed in [knowledge.yaml](config/knowledge.yaml), for now by hand and for the simulated
world; `knowledge_file:=...` selects another file. Positions are estimates that help to choose a
viewpoint. An object that is not in the file can be fetched if the command names its furniture
("the tape from the table").

- One object at a time, with at most 3 detections, 3 picks and 12 drives per command.
- Before every drive the arm is folded (the claw stays closed) and the Kinect looks down. If that
  fails, the robot does not drive.
- The agent remembers the last 10 places, what is in the claw and where objects were seen, until
  it is closed. "Drive back" is the start of the command, or the place before if the robot has
  not driven in this command.
- If the object is lost on the way, the robot returns to where the command started and says so. An
  object that fell on the robot itself cannot be picked up again.
- At the end the claw only opens. The folded arm holds the object above the robot, so it falls onto
  the robot and rides along on the next drive; the answer says so. Take it off by hand.

## Camera images

With the vision file of the language model (see Setup), the agent can also judge single images of
the Kinect and the wrist camera. You can ask "What do you see on the table?", and some steps of
fetching are checked with an image:

| Check | When | Image |
|---|---|---|
| `visible` | nothing was detected | Kinect |
| `outlined` | after a detection: is it the wanted object? | part of the Kinect image around it |
| `lost` | the claw has lost the object during a drive: where is it? | wrist |
| `in_claw` | after picking and before opening the claw | wrist |

- The answer is a second opinion. It is added to the result of the step and never replaces the
  measured one, such as the claw position. If both disagree, the result says so.
- Only checks that proved reliable enough run on their own: `AUTOMATIC` in
  [vision.py](arips_rai/vision.py). The numbers are in
  [the notes](../docs/engineering/language-agent.md#camera-images); they hold for the simulation only.
- Without the vision file, camera image or answer, the step goes on without the check.
- `vision:=false` switches all of it off.
- The images and answers of the last 20 commands that used one are in `~/.ros/arips_rai_images`
  (`vision_log:=...`, empty for none), one folder per command with `answers.jsonl`.

## Setup

`<ws>` is the colcon workspace. The two folders are marked for colcon to skip them.

1. RAI with the Lyrical patch, in its own Python environment:

   ```bash
   sudo apt install ros-lyrical-tf-transformations
   cd <ws> && mkdir -p third_party && touch third_party/COLCON_IGNORE
   git clone https://github.com/RobotecAI/rai.git third_party/rai
   git -C third_party/rai checkout 0b19ba9
   git -C third_party/rai apply ../../src/arips_ros2/patches/rai-0b19ba9-lyrical.patch
   uv venv --python /usr/bin/python3 --system-site-packages .venv-rai
   VIRTUAL_ENV=$PWD/.venv-rai uv pip install -c src/arips_ros2/arips_rai/constraints.txt \
       -e third_party/rai/src/rai_core
   ```

2. Language model, in `<ws>/llm` (also with a `COLCON_IGNORE`):
   - `llm/llama.cpp/`: both archives `llama-b13368-bin-ubuntu-cuda-13.5-x64` and
     `cudart-llama-b13368-bin-ubuntu-cuda-13.5-x64` of the
     [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b13368), unpacked
     with `--strip-components=1`
   - `llm/models/`: `Qwen3.5-9B-UD-Q4_K_XL.gguf` from
     [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF)
   - for camera images also `mmproj-F16.gguf` from there, saved as
     `llm/models/mmproj-Qwen3.5-9B-F16.gguf`. The start script uses it if it exists. It needs
     about 1.3 GB more GPU memory, including a second slot for these questions.

3. `colcon build --packages-up-to arips_rai` in `<ws>`.

On another computer, choose the llama.cpp build for its CPU, GPU and driver. The server URL is
set in [config.toml](config/config.toml), model file, vision file, context size, slots and GPU
layers are options of [start_llm_server.sh](scripts/start_llm_server.sh).

## Tests

All use a fake navigation and fake skills and need `<ws>` sourced. The stop tests cancel all goals
in their ROS domain, so use one without a running robot or simulation.

```bash
export ROS_DOMAIN_ID=42
cd <ws>/src/arips_ros2/arips_rai
# Tools, stop handling and image questions, without the language model
<ws>/.venv-rai/bin/python -m pytest -p no:launch_testing -p no:launch_ros test
# 50 commands with the language model, the server must be running
cd config && export PYTHONPATH=$PYTHONPATH:../test
<ws>/.venv-rai/bin/python ../test/eval_llm.py                   # object_skills:=false
<ws>/.venv-rai/bin/python ../test/eval_llm.py --object-skills
# Fetching objects, with failures of the skills
<ws>/.venv-rai/bin/python ../test/eval_fetch.py
<ws>/.venv-rai/bin/python ../test/eval_fetch.py --held-back
# Real answers of the model about labelled images; the evaluations above use invented ones
<ws>/.venv-rai/bin/python ../test/eval_vision.py
```

Run the evaluations after changing the prompt, the tools, the model or the server options. With
`--one-conversation`, some answers differ because the test moves the robot between commands.

To try the UIs without a robot, start `test/fake_skills.py`, or `test/fake_nav.py` for driving
only.
