#!/usr/bin/env bash
# Serve Strata for Test 2 on loopback with the trained loop adapter loaded at depth two.
# Each request picks its own depth with "loop_passes": 1 (stock) or 2 (trained loop).
# Usage: STRATA_API_KEY=... serve_strata.sh [port] [trace-log]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PORT=${1:-8080}
LOG=${2:-$PWD/strata_trace.log}
DEST=${DEST:-/opt/qwen4study/strata}
: "${STRATA_API_KEY:?Set STRATA_API_KEY}"
ENGINE=$(realpath "$DEST/$(cat "$DEST/native_binary.txt")")
CONFIG=$(mktemp)
cat > "$CONFIG" <<JSON
{"exe": "$ENGINE", "cwd": "$DEST", "arch": "qwen4exp_q4_lite", "backend": "cuda",
 "tokenizer": "$DEST/tokenizer", "model_name": "qwen4-35b-a3b-ultra", "engine_ready_s": 600,
 "args": ["--model", "$DEST/Qwen4-35B-A3B-Ultra.strata", "--ple-gguf", "$DEST/Qwen4-35B-A3B-PLE-Q8_0.gguf",
          "--max-ctx", "163840"],
 "qwen4_loop": "$DEST/Qwen4-35B-A3B-Loop.safetensors", "drafting": "off", "effort": "high", "thinking": "on",
 "open_browser": false, "fit_max_tokens": false, "host": "127.0.0.1", "port": $PORT}
JSON
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} PYTHONUNBUFFERED=1
export PYTHONPATH="$DEST/control:$DEST/control/tools" STRATA_DATA_DIR="$DEST/data"
export LD_LIBRARY_PATH="$(dirname "$ENGINE")"
cd "$DEST/control"
./python/bin/python3 "$HERE/strata_trace_wrapper.py" --engine strata --config "$CONFIG" \
  --host 127.0.0.1 --port "$PORT" --no-fit-max-tokens --offline 2>&1 | tee "$LOG"
