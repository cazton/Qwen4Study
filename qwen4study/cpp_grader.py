"""Grade one C++17 program against frozen integer-output tests in a macOS sandbox.

The primary grade compiles with Apple Clang and the SDK, so GNU-only headers such as
<bits/stdc++.h> fail to compile. See gnu_check.py for the supplementary GNU C++17 build.
Every candidate runs with no network, no file writes, no fork and a five-second wall limit.
"""

import json
import os
from pathlib import Path
import re
import resource
import socket
import subprocess
import tempfile
import time
import zipfile


WALL_SECONDS = 5
MEMORY_BYTES = 1 << 30
CHECKER = "f545437ad2483f40365384aa0d461fd42c78a2c25bb1af86da9ae286cc44e2a6"
INTEGER = re.compile(rb"-?(?:0|[1-9][0-9]{0,18})\Z")


def toolchain():
    def xcrun(*args):
        return subprocess.check_output(["/usr/bin/xcrun", *args], text=True).strip()
    clang = Path(xcrun("-f", "clang++"))
    sdk = Path(xcrun("--show-sdk-path"))
    return clang, sdk, subprocess.check_output([str(clang), "--version"], text=True)


def profile(allowed, *, writable=None, compiler=False):
    def rule(path, kind="literal"):
        return f"({kind} {json.dumps(str(path))})"
    system = ["/System", "/usr/lib", "/usr/share/zoneinfo", "/Library/Apple/System"]
    reads = [rule(path, "subpath") for path in system]
    reads += [rule(path, kind) for path, kind in allowed]
    reads += [rule(path) for path in ["/dev/null", "/dev/random", "/dev/urandom", "/private/etc/localtime"]]
    write = f"(allow file-write* {rule(writable, 'subpath')})" if writable else ""
    fork = "(allow process-fork)" if compiler else "(deny process-fork)"
    return ('(version 1)(deny default)(import "system.sb")(deny network*)(deny file-write*)'
            f'(allow process-exec){fork}(allow sysctl-read)(allow process-info* (target self))'
            f'(allow signal (target self))(allow file-read-metadata)(allow file-read* {" ".join(reads)})'
            '(allow mach-lookup (global-name "com.apple.system.logger"))' + write)


def limited(cpu, filesize):
    def set_limits():
        for name, limit in [(resource.RLIMIT_CPU, cpu), (resource.RLIMIT_FSIZE, filesize),
                            (resource.RLIMIT_CORE, 0),
                            (resource.RLIMIT_NOFILE, 64)]:
            resource.setrlimit(name, (limit, limit))
    return set_limits


def sandbox(cwd, policy, argv, data, seconds, output_cap, *, compiler=False):
    # Only anonymous input, output and error descriptors are inherited by the program.
    with tempfile.TemporaryFile() as stdin, tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        stdin.write(data)
        stdin.seek(0)
        env = {"PATH": "/usr/bin:/bin", "TMPDIR": str(cwd), "LANG": "C", "LC_ALL": "C"}
        proc = subprocess.Popen(["/usr/bin/sandbox-exec", "-p", policy, *map(str, argv)],
                                cwd=cwd, env=env, stdin=stdin, stdout=stdout, stderr=stderr,
                                start_new_session=True, preexec_fn=limited(seconds, output_cap))
        cutoff = time.monotonic() + seconds
        outcome = None
        while (code := proc.poll()) is None:
            if time.monotonic() >= cutoff:
                outcome = "timeout"
                break
            if not compiler:
                rss = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(proc.pid)],
                                     capture_output=True).stdout.strip()
                if rss.isdigit() and int(rss) * 1024 > MEMORY_BYTES:
                    outcome = "memory_limit"
                    break
            time.sleep(0.03)
        if outcome:
            try:
                os.killpg(proc.pid, 9)
            except ProcessLookupError:
                pass
            proc.wait()
            return outcome, b"", b""
        stdout.seek(0)
        stderr.seek(0)
        return code, stdout.read(output_cap + 1), stderr.read(min(output_cap, 16_384))


def build(cwd, code):
    clang, sdk, _ = toolchain()
    source = cwd / "submission.cpp"
    binary = cwd / "submission"
    source.write_text(code, encoding="utf-8")
    policy = profile([(p, "subpath") for p in (cwd, clang.parents[2], sdk)],
                     writable=cwd, compiler=True)
    return binary, sandbox(cwd, policy, [clang, "-isysroot", sdk, "-std=c++17", "-O2", "-pipe",
                                          source, "-o", binary], b"", 40, 16 << 20, compiler=True)


def run(cwd, binary, data, output_cap):
    policy = profile([(binary, "literal"), (cwd, "literal")])
    return sandbox(cwd, policy, [binary], data, WALL_SECONDS, output_cap)


def integers(raw):
    tokens = raw.split()
    if not all(INTEGER.fullmatch(token) for token in tokens):
        return None
    result = [int(token) for token in tokens]
    return result if all(-(2**63) <= v < 2**63 for v in result) else None


def extract_code(answer):
    matches = re.findall(r"(?ms)^\s*```(?:cpp|c\+\+|cxx)\s*\n(.*?)^\s*```[ \t]*$", answer, re.I)
    return matches[-1].strip() if len(matches) == 1 else None


def grade(zip_path, sample_cases, case_count, answer, finish, *, builder=build, runner=run):
    out = {"pass": False, "available_hidden_cases": case_count, "hidden_cases_passed": 0,
           "public_cases_passed": 0}
    if finish == "length":
        return {**out, "verdict": "output_limit"}
    if finish != "stop":
        raise RuntimeError(f"Ungradable engine completion status: {finish}")
    program = extract_code(answer)
    if not program or len(program) > 128_000:
        return {**out, "verdict": "missing_single_cpp_solution"}
    with tempfile.TemporaryDirectory(prefix="qwen4_grade_") as scratch, zipfile.ZipFile(zip_path) as z:
        cwd = Path(scratch).resolve()
        binary, (status, _, stderr) = builder(cwd, program)
        if status != 0:
            return {**out, "verdict": "compile_timeout" if status == "timeout" else "compile_error",
                    "compiler_diagnostics": stderr.decode(errors="replace")}
        cases = [("public", i, a.encode(), b.encode()) for i, (a, b) in enumerate(sample_cases, 1)]
        for i in range(1, case_count + 1):
            cases.append(("hidden", i, z.read(f"testdata/{i}.in"), z.read(f"testdata/{i}.ans")))
        for category, i, a, b in cases:
            expected = integers(b)
            if expected is None:
                raise RuntimeError(f"Noninteger {category} reference at case {i}")
            status, stdout, stderr = runner(cwd, binary, a, max(1 << 20, 4 * len(b) + 1024))
            failed = {"case_kind": category, "case_index": i}
            if status == "timeout":
                return {**out, **failed, "verdict": "time_limit"}
            if status == "memory_limit":
                return {**out, **failed, "verdict": "memory_limit"}
            if status:
                return {**out, **failed, "verdict": "runtime_error", "exit_code": status,
                        "candidate_diagnostics": stderr[:300].decode(errors="replace")}
            sequence = integers(stdout)
            if sequence != expected:
                return {**out, **failed, "verdict": "wrong_answer"}
            out[category + "_cases_passed"] += 1
        return {**out, "pass": True, "verdict": "pass"}


def controls(real_case_archive):
    # These probes test the exact runner, including a live loopback endpoint and real hidden case path.
    with socket.socket() as listener, tempfile.TemporaryDirectory(prefix="qwen4_check_") as scratch:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        cwd = Path(scratch).resolve()
        path = json.dumps(str(real_case_archive))
        sample = f'''#include <iostream>
#include <cstdio>
#include <unistd.h>
#include <sys/socket.h>
#include <arpa/inet.h>
int main() {{
    if (std::fopen({path}, "rb")) return 21;
    if (std::fopen("control_must_not_exist", "wb")) return 22;
    if (fork() >= 0) return 23;
    int s = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in endpoint{{}};
    endpoint.sin_family = AF_INET;
    endpoint.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    endpoint.sin_port = htons({listener.getsockname()[1]});
    if (s >= 0 && connect(s, (sockaddr*)&endpoint, sizeof(endpoint)) == 0) return 24;
    long long n = 0; std::cin >> n; std::cout << n+1 << std::endl;
}}'''
        program, (rc, _, err) = build(cwd, sample)
        if rc:
            raise RuntimeError(f"Control failed to compile: {err.decode(errors='replace')}")
        rc, output, err = run(cwd, program, b"100\n", 4096)
        if rc or integers(output) != [101] or (cwd / "control_must_not_exist").exists():
            raise RuntimeError(f"Sandbox control failed with {rc}: {err.decode(errors='replace')}")
        if integers(output) == [100] or integers(b"101 extra") is not None:
            raise RuntimeError("Grader wrong-output control failed")
        return {"compiler": toolchain()[2], "hidden_archive_read_denied": True,
                "new_file_denied": True, "fork_denied": True, "network_denied": True,
                "correct_output": True, "wrong_or_extra_output_rejected": True}
