#!/bin/bash
# Serve Qwen3.5-9B with llama.cpp on localhost (OpenAI compatible API on /v1).
#
# Options: --llm-dir DIR (with llama.cpp/ and models/), --model FILE, --port N, --slots N,
#          --context N (tokens per slot), --gpu-layers N|all,
#          --mmproj FILE|none (vision projector, default: the one in models/ if it exists)
set -e

llm_dir="$HOME/colcon_ws/llm"
model=""
port=8091
slots=""
mmproj=""
context=16384
gpu_layers=all

while [ $# -gt 0 ]; do
    case "$1" in
        --llm-dir) llm_dir="$2" ;;
        --model) model="$2" ;;
        --port) port="$2" ;;
        --slots) slots="$2" ;;
        --context) context="$2" ;;
        --mmproj) mmproj="$2" ;;
        --gpu-layers) gpu_layers="$2" ;;
        *) echo "Unknown option $1" >&2; exit 1 ;;
    esac
    shift 2
done
model="${model:-$llm_dir/models/Qwen3.5-9B-UD-Q4_K_XL.gguf}"
if [ -z "$mmproj" ]; then
    mmproj="$llm_dir/models/mmproj-Qwen3.5-9B-F16.gguf"
    [ -f "$mmproj" ] || mmproj=none
fi
vision=()
if [ "$mmproj" != none ]; then
    # The cameras have 640x480 pixels, which is 300 tokens
    vision=(--mmproj "$mmproj" --image-max-tokens 400)
    # Questions about images use the last slot, so that the conversation of the agent stays cached
    slots="${slots:-2}"
fi
slots="${slots:-1}"

args=(
    --model "$model" --alias qwen3.5-9b --offline
    --host 127.0.0.1 --port "$port" --no-ui
    --gpu-layers "$gpu_layers" --flash-attn on
    # --ctx-size is shared by all slots
    --parallel "$slots" --ctx-size "$((context * slots))"
    --cache-type-k q8_0 --cache-type-v q8_0
    # Both keep copies of the context in system RAM. A few checkpoints are needed to continue
    # a conversation without reading it again: the recurrent layers cannot be rolled back.
    --cache-ram 0 --ctx-checkpoints 4
    # With thinking, the model sometimes writes tool calls into its thoughts.
    --jinja --reasoning off
    "${vision[@]}"
)
exec "$llm_dir/llama.cpp/llama-server" "${args[@]}"
