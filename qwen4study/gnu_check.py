"""Regrade the unchanged saved programs with GNU C++17 as a supplementary check.

The primary grade asked for portable C++17 and compiled with Apple Clang. Many otherwise working
programs included the GNU-only header <bits/stdc++.h>. This module builds the same saved code with
GCC so a reader can separate "used a GNU header" from "the algorithm is wrong". It never asks a model
for a new answer and never changes a primary grade.

Set QWEN4STUDY_GXX to a GCC C++ driver (default: Homebrew GCC 15 at /opt/homebrew/bin/g++-15).
"""

import json
import os
from pathlib import Path
import subprocess

from .cpp_grader import WALL_SECONDS, grade, profile, sandbox, toolchain

GXX = os.environ.get("QWEN4STUDY_GXX", "/opt/homebrew/bin/g++-15")
HOMEBREW_RUNTIME = ("isl", "libmpc", "mpfr", "gmp", "zstd")


def gcc_grader():
    """Return (compiler version, builder, runner) with the same sandbox rules as the Clang grader."""
    gcc = Path(GXX).resolve()
    clang, sdk, _ = toolchain()
    support = [gcc.parents[1], clang.parents[2], sdk]
    support += [p for p in (Path("/opt/homebrew/opt", name).resolve() for name in HOMEBREW_RUNTIME) if p.exists()]

    def build(cwd, code):
        source, binary = cwd / "submission.cpp", cwd / "submission"
        source.write_text(code, encoding="utf-8")
        policy = profile([(p, "subpath") for p in (cwd, *support)], writable=cwd, compiler=True)
        args = [gcc, "-isysroot", sdk, "-B" + str(clang.parent) + "/", "-mmacosx-version-min=15.0",
                "-std=gnu++17", "-O2", source, "-o", binary]
        return binary, sandbox(cwd, policy, args, b"", 40, 16 << 20, compiler=True)

    def run(cwd, binary, data, cap):
        policy = profile([(binary, "literal"), (cwd, "literal"), (gcc.parents[1] / "lib", "subpath")])
        return sandbox(cwd, policy, [binary], data, WALL_SECONDS, cap)

    version = subprocess.check_output([str(gcc), "--version"], text=True).splitlines()[0]
    return version, build, run


def regrade_pair(evidence, archives, question):
    """Grade both saved answers for one ladder question under GCC. Returns verdicts by arm."""
    evidence, archives = Path(evidence), Path(archives)
    frozen = json.loads((evidence / "questions" / (question["id"] + ".json")).read_bytes())
    _, builder, runner = gcc_grader()
    out = {}
    for arm in ("stock", "trained_loop"):
        folder = evidence / "attempts" / f"{question['display_number']:02d}_{question['id']}_{arm}"
        choice = json.loads((folder / "response.json").read_bytes())["choices"][0]
        out[arm] = grade(archives / (question["id"] + ".zip"), frozen["provenance"]["samples"],
                         question["archive_cases"], choice["message"].get("content") or "",
                         choice["finish_reason"], builder=builder, runner=runner)
    return out
