#!/usr/bin/env bash
# Test 2 staging on a Linux x86_64 host with one NVIDIA GPU (80 GB class) and CUDA 12 drivers.
# Downloads the pinned Strata v0.2.29 release, Ultra weights, Q8 PLE table, trained loop adapter and tokenizer.
# About 57 GB of free disk is needed for the files and their extraction.
set -euo pipefail
umask 077
DEST=${DEST:-/opt/qwen4study/strata}
mkdir -p "$DEST/tokenizer_hf"
cd "$DEST"
GH=https://github.com/Niko1221/Strata/releases/download/v0.2.29
HF=https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/be0314cb8e869650794a139c336a62af475ec561
CONTROL=strata-control-0.1.77-linux-x86_64.tar.gz
ENGINE=strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda12.tar.gz

fetch() {
  local url="$1" path="$2" len="$3" hash="$4"
  if [ ! -f "$path" ]; then
    curl --proto '=https' --tlsv1.2 --retry 2 -fsSL "$url" -o "$path.partial"
    test "$(stat -c %s "$path.partial")" = "$len"
    printf '%s  %s\n' "$hash" "$path.partial" | sha256sum -c -
    mv -n -- "$path.partial" "$path"
  fi
  test "$(stat -c %s "$path")" = "$len"
  printf '%s  %s\n' "$hash" "$path" | sha256sum -c -
}

fetch "$GH/$CONTROL" "$CONTROL" 96666553 211d41214fe31399e2e84acf320ce56c974bf5eb5c000853a5e55165f6c9bc82
fetch "$GH/$ENGINE" "$ENGINE" 1192429244 e6e77574c29c99a69d4c3997058c7fbc15a4db94b6bdb4de3403d03264f9104c
fetch "$HF/Qwen4-35B-A3B-Ultra.strata" Qwen4-35B-A3B-Ultra.strata 28078309376 63c6473c4e561457590e9b209ad6b0366011a60fdec12f6d74781e2bb2205438
fetch "$HF/Qwen4-35B-A3B-PLE-Q8_0.gguf" Qwen4-35B-A3B-PLE-Q8_0.gguf 21760423792 d40e5a44c5859d1a9c215c219feb1108d212898f8f3b74565703e3147d7bbf56
fetch "$HF/Qwen4-35B-A3B-Loop.safetensors" Qwen4-35B-A3B-Loop.safetensors 147355424 072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2
fetch "$HF/tokenizer/tokenizer.json" tokenizer_hf/tokenizer.json 13305274 acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e
fetch "$HF/tokenizer/tokenizer_config.json" tokenizer_hf/tokenizer_config.json 8645 316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9
fetch "$HF/tokenizer/chat_template.jinja" tokenizer_hf/chat_template.jinja 11897 33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0
fetch "$HF/tokenizer/generation_config.json" tokenizer_hf/generation_config.json 201 fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc

python3 - <<PY
import pathlib, tarfile
for archive, folder in [("$CONTROL", "control"), ("$ENGINE", "engine")]:
    p = pathlib.Path(folder)
    if not p.exists():
        p.mkdir()
        with tarfile.open(archive) as bundle:
            bundle.extractall(p, filter="data")
PY
find engine -type f -name strata-q4-lite -perm -100 > native_binary.txt
test "$(wc -l < native_binary.txt)" -eq 1
(cd control && ./python/bin/python3 - <<'PY'
import sys
from pathlib import Path
from strata_control import qwen4_family
sys.path.insert(0, str(Path("tools").resolve()))
import strata_tokenizer
strata_tokenizer.extract_hf(Path("../tokenizer_hf"), Path(".."), pre=qwen4_family.TOKENIZER_PRE)
PY
)
test -f tokenizer/vocab.json && test -f tokenizer/merges.txt && test -f tokenizer/chat_template.jinja
echo "Strata staged in $DEST"
