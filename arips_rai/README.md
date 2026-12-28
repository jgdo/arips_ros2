# arips_rai

Drives ARIPS to named locations by text command ("Fahr erst in den Flur und dann ins Büro").
A [RAI](https://github.com/RobotecAI/rai) agent with a local Qwen3.5-9B picks the location by
name. The pose comes from the [semantic map](../arips_semantic_map), and Nav2 drives, including
opening doors. The model never sees or sets coordinates.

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

In the simulation add `use_sim_time:=true`. With `start_llm:=false` an already running
`scripts/start_llm_server.sh` is used, so the agent can be restarted without loading the model.

**Stop:** the *Stop driving* button of the dashboard works with both UIs. It calls
`/arips_rai/stop` (`std_srvs/Trigger`), which cancels all `/navigate_to_pose` goals without
asking the language model, and blocks further drives of the current command. In the dashboard,
"stop" can also be typed. Ending the agent does **not** stop a drive in progress.

Only one UI can run at a time; a second agent refuses to start.

| Interface of `ui:=ros` | Type | |
|---|---|---|
| `/arips_rai/user_text` | `std_msgs/String` | command |
| `/arips_rai/reply` | `std_msgs/String` | answer |
| `/arips_rai/status` | `std_msgs/String` | `ready` or the current tool call, every second |

## Named locations

Add them with *Add location* in the semantic map panel of RViz: click and drag to set position
and heading, then enter the names, separated by commas. The first is the main name, the others
are aliases. Drag the marker to change a location, right-click it to delete it. The agent uses
changes at once.

*Save locally* writes the map on the computer running RViz. Save to
`arips_semantic_map/maps/map_lu.yaml` in the source folder, then deploy and rebuild, to keep it.
*Load on robot* opens a file on the computer running the semantic map server.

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

3. `colcon build --packages-up-to arips_rai` in `<ws>`.

On another computer, choose the llama.cpp build for its CPU, GPU and driver. The server URL is
set in [config.toml](config/config.toml), model file, context size, slots and GPU layers are
options of [start_llm_server.sh](scripts/start_llm_server.sh).

## Tests

Both use a fake navigation and need `<ws>` sourced.

```bash
export ROS_DOMAIN_ID=42
cd <ws>/src/arips_ros2/arips_rai
# Tools and stop handling, without the language model
<ws>/.venv-rai/bin/python -m pytest -p no:launch_testing -p no:launch_ros test
# 50 commands with the language model, the server must be running
cd config && PYTHONPATH=$PYTHONPATH:../test <ws>/.venv-rai/bin/python ../test/eval_llm.py
```

Run the evaluation after changing the prompt, the tools, the model or the server options. With
`--one-conversation`, some answers differ because the test moves the robot between commands.

To try the UIs without a robot, start `test/fake_nav.py`.
