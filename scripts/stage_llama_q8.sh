#!/usr/bin/env bash
# Test 1 staging on a Linux host with one NVIDIA GPU (80 GB class) and CUDA 12 drivers.
# Downloads the pinned llama.cpp loop build and the three Q8_0 weight shards, verifying every SHA-256.
# The two-pass loop export (sushi_v1_two_pass.gguf) is produced by scripts/export_two_pass.py.
set -euo pipefail
umask 077
DEST=${DEST:-/opt/qwen4study/llama}
mkdir -p "$DEST/weights"
cd "$DEST"
export LC_ALL=C
REV=d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e
WEIGHTS=https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/$REV
RUNTIME=https://github.com/internet-projects/looped-qwen4/releases/download/llama-4066b9d-loop4/looped-qwen4-llama-linux-x64-cuda12.zip

check() { printf '%s  %s\n' "$1" "$2" | sha256sum -c -; }
fetch() {
  local url=$1 path=$2 digest=$3
  if test -f "$path"; then check "$digest" "$path"; return; fi
  curl --fail --location --silent --show-error --retry 2 --continue-at - --output "$path.partial" "$url"
  check "$digest" "$path.partial"
  mv "$path.partial" "$path"
}

fetch "$RUNTIME" engine.zip c644b12ad926faf5cf59951a8411bde73941fae768eae3d038e22b03d16bff36
fetch "$WEIGHTS/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf" weights/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf b03df4acf9c15005f646f0fe5800e08f6612d8e91542037c5efec740752afe97
fetch "$WEIGHTS/Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf" weights/Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf 3c4409015f3c39342f41797094ba5d0789c4001c8cf5ad0162292f9737146ff7
fetch "$WEIGHTS/Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf" weights/Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf 1711040e2f336c3772a028c25efd184327278ee07461ae4f2e913da883f15a8d
test -d engine || python3 -m zipfile -e engine.zip engine
bin=$(find "$PWD/engine" -type f -name llama-server)
chmod 700 "$bin"
LD_LIBRARY_PATH="$(dirname "$bin")" "$bin" --version
if test -f sushi_v1_two_pass.gguf; then
  check 0995ed9c51bc0ed3271d62211d9f2dd152b81548ac63453b4e2f315e91a01c8c sushi_v1_two_pass.gguf
else
  echo "Copy sushi_v1_two_pass.gguf from scripts/export_two_pass.py into $DEST before serving the loop arm."
fi
