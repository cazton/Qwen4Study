#!/usr/bin/env bash
# Serve one Test 1 arm on loopback. Usage: serve_llama.sh normal|loop [port]
# Start one arm, run `python -m qwen4study collect-q8 --normal-url ...`, stop it, then do the same for loop.
set -euo pipefail
ARM=${1:?normal or loop}
PORT=${2:-8081}
DEST=${DEST:-/opt/qwen4study/llama}
bin=$(find "$DEST/engine" -type f -name llama-server)
export LD_LIBRARY_PATH="$(dirname "$bin")" CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
args=("$bin" --model "$DEST/weights/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf"
  --host 127.0.0.1 --port "$PORT" --alias qwen4-35b-a3b-q8-study
  --ctx-size 163840 --parallel 1 --jinja --n-gpu-layers 99 --threads 4 --threads-batch 4
  --cache-ram 0 --reasoning-format deepseek --offline --no-context-shift --timeout 7200 --verbosity 4)
if test -n "${LLAMA_API_KEY:-}"; then
  key=$(mktemp); printf '%s\n' "$LLAMA_API_KEY" > "$key"; args+=(--api-key-file "$key")
fi
case "$ARM" in
  normal) ;;
  loop) args+=(--loop-file "$DEST/sushi_v1_two_pass.gguf" --loop 2 --loop-cd 0) ;;
  *) echo "Unknown arm: $ARM" >&2; exit 2 ;;
esac
exec "${args[@]}"
