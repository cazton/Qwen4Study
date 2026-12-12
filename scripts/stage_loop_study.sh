#!/usr/bin/env bash
# Loop study staging on a Linux host with NVIDIA GPUs (80 GB class) and CUDA 12 drivers.
# Downloads the pinned llama.cpp loop build, the official loop file, and the Q8_0 and Q4_K_M weights; checks every SHA-256.
set -euo pipefail
umask 077
DEST=${DEST:-/opt/qwen4study/loop}
mkdir -p "$DEST/q8" "$DEST/q4"
cd "$DEST"
export LC_ALL=C
REV=a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11
W=https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/$REV
R=https://github.com/internet-projects/looped-qwen4/releases/download

check() { printf '%s  %s\n' "$1" "$2" | sha256sum -c --quiet -; }
fetch() {
  local url=$1 path=$2 sum=$3
  if test -f "$path"; then check "$sum" "$path"; return; fi
  curl --fail --location --silent --show-error --retry 5 --continue-at - --output "$path.partial" "$url"
  check "$sum" "$path.partial"
  mv "$path.partial" "$path"
}

# Engine: release loop4 (release loop5 states its binaries are unchanged; loop5 adds the v2.2 loop file below)
fetch "$R/llama-4066b9d-loop4/looped-qwen4-llama-linux-x64-cuda12.zip" engine.zip c644b12ad926faf5cf59951a8411bde73941fae768eae3d038e22b03d16bff36
fetch "$R/llama-4066b9d-loop5/looped-qwen4-loop.gguf" looped-qwen4-loop.gguf a9388bb7be806a0546b0605c7af93645a4a04b32b22c8593b1c96d9e37136dd0
fetch "$W/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf" q8/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf b03df4acf9c15005f646f0fe5800e08f6612d8e91542037c5efec740752afe97
fetch "$W/Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf" q8/Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf 3c4409015f3c39342f41797094ba5d0789c4001c8cf5ad0162292f9737146ff7
fetch "$W/Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf" q8/Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf 1711040e2f336c3772a028c25efd184327278ee07461ae4f2e913da883f15a8d
fetch "$W/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" q4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf 3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c
fetch "$W/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf" q4/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf 5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634
fetch "$W/Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf" q4/Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf 70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7
test -d engine || python3 -m zipfile -e engine.zip engine
bin=$(find "$PWD/engine" -type f -name llama-server)
chmod 700 "$bin"
LD_LIBRARY_PATH="$(dirname "$bin")" "$bin" --version
# Warm the page cache before timing anything: the model keeps a large lookup table in host memory.
cat q8/*.gguf q4/*.gguf > /dev/null
echo "Staged in $DEST"
