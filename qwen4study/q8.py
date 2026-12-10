"""Test 1: the publisher's ten LiveCodeBench v6 problems on llama.cpp CUDA, Q8_0, normal versus trained loop.

Both arms use the same Q8_0 weights, the same llama.cpp build with loop support, the same prompts in the
same order, high reasoning, seed 42, temperature 1.0, top-p 0.95, a 163,840-token context and a
131,072-token answer allowance. The trained arm adds a two-pass export of the published adapter with
LoopCD contrast turned off. Each arm answers every question once. Nothing is retried.

Grading runs the official LiveCodeBench `testing_util.run_test` (pinned commit) inside a macOS sandbox
with no network and no file writes, on the public and private cases of each problem.
"""

from collections import Counter
import ast
import base64
import json
from pathlib import Path
import pickletools
import re
import statistics
import subprocess
import time
import urllib.request
import zlib

from .receipts import digest, load, save, stamp

ARMS = ("normal", "loop")
CONTEXT, OUTPUT = 163_840, 131_072
LCB_COMMIT = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
LCB_DATASET = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl"


# ---------------------------------------------------------------- frozen inputs

def request(evidence, row, model):
    """Rebuild the exact request for one frozen question and check its hash and controls."""
    raw = (Path(evidence) / "questions" / (row["id"] + ".json")).read_bytes()
    if digest(raw) != row["sha256"]:
        raise ValueError("Frozen question bytes changed: " + row["id"])
    prompt = json.loads(raw)
    if (prompt["seed"], prompt["temperature"], prompt["top_p"], prompt["reasoning_effort"]) != (42, 1.0, 0.95, "high"):
        raise ValueError("Frozen request controls changed: " + row["id"])
    prompt.update(model=model, max_tokens=OUTPUT, cache_prompt=False,
                  chat_template_kwargs={"enable_thinking": True})
    return prompt


def http(url, path, body=None, key="", timeout=8):
    req = urllib.request.Request(url.rstrip("/") + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as response:
        return json.loads(response.read())


# ---------------------------------------------------------------- live collection

def collect(evidence, urls, key="", model="qwen4-35b-a3b-q8-study"):
    """Send all ten questions to one arm, then the other. `urls` maps arm -> running llama-server URL.

    Run only one server at a time if your GPU cannot hold both. Collection for an arm refuses to start
    if that arm's attempt folders already exist, so a partial run is never silently overwritten.
    """
    evidence = Path(evidence)
    info = load(evidence / "protocol.json")
    for arm in [a for a in ARMS if a in urls]:
        for row in info["order"]:
            folder = evidence / "attempts" / f"{arm}_{row['id']}"
            folder.mkdir(mode=0o700, parents=True)
            payload = request(evidence, row, model)
            save(folder / "dispatch.json", {"arm": arm, "question": row, "request": payload, "submitted_utc": stamp()})
            start = time.monotonic()
            answer = http(urls[arm], "/v1/chat/completions", payload, key, timeout=7200)
            elapsed = time.monotonic() - start
            save(folder / "answer.json", answer)
            choice, = answer["choices"]
            usage = answer["usage"]
            if choice["finish_reason"] not in ("stop", "length"):
                raise ValueError(f"Unrecognized completion outcome: {arm} {row['id']}")
            if not 0 < usage["completion_tokens"] <= OUTPUT or usage["total_tokens"] > CONTEXT:
                raise ValueError(f"Invalid completion usage: {arm} {row['id']}")
            save(folder / "receipt.json", {"seconds": elapsed, "received_utc": stamp(),
                                           "finish_reason": choice["finish_reason"], "usage": usage})
            print(f"{arm} {row['id']}: {usage['completion_tokens']} tokens in {elapsed:.0f} s", flush=True)


# ---------------------------------------------------------------- reference cases

def case_fingerprint(row):
    """SHA-256 of the fields grading depends on, exactly as stored in the dataset row."""
    keep = {k: row[k] for k in ("question_id", "public_test_cases", "private_test_cases", "metadata")}
    return digest(json.dumps(keep, sort_keys=True, ensure_ascii=False).encode())


def fetch_cases(evidence, cases, dataset=None):
    """Extract the ten reference rows from LiveCodeBench test6.jsonl and verify each case fingerprint.

    Pass a local copy of test6.jsonl as `dataset`, or let this download it from Hugging Face.
    """
    evidence, cases = Path(evidence), Path(cases)
    index = {row["id"]: row for row in load(evidence / "reference_case_index.json")}
    cases.mkdir(parents=True, exist_ok=True)
    if dataset is None:
        dataset = cases / "test6.jsonl"
        if not dataset.exists():
            urllib.request.urlretrieve(LCB_DATASET, dataset)
    found = {}
    with open(dataset, "rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row.get("question_id"))
            if key in index and case_fingerprint(row) == index[key]["cases_sha256"]:
                found[key] = row
    missing = sorted(set(index) - set(found))
    if missing:
        raise RuntimeError("Reference rows not found with matching fingerprints: " + ", ".join(missing))
    for key, row in found.items():
        (cases / (key + ".json")).write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    print(f"Verified {len(found)} reference rows in {cases}")


# ---------------------------------------------------------------- sandboxed grading

class Grader:
    """Run the pinned official LiveCodeBench evaluator for one candidate in a no-network sandbox.

    `evaluator` is lcb_runner/evaluation/testing_util.py from LiveCodeBench at LCB_COMMIT.
    `python` is an interpreter with numpy installed (a virtual environment is fine).
    """

    WORKER = """import json,sys,importlib.util,resource
resource.setrlimit(resource.RLIMIT_CPU,(120,120))
resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
s=importlib.util.spec_from_file_location('pinned_evaluator',sys.argv[1]);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
data=json.load(sys.stdin)
result,metadata=m.run_test(data['sample'],test=data['candidate'],timeout=6)
print(json.dumps({'bits':[bool(x==True) for x in result],'code':metadata.get('error_code')}))
"""

    def __init__(self, evaluator, python, cases, workdir):
        self.evaluator, self.python = Path(evaluator).resolve(), Path(python)
        self.cases, self.box = Path(cases).resolve(), Path(workdir).resolve()
        self.box.mkdir(parents=True, exist_ok=True)
        if any(self.box.iterdir()):
            raise RuntimeError("The grader work directory must be empty.")
        env_root = self.python.parent.parent.resolve()
        reads = ["/System", "/usr/lib", "/usr/share/zoneinfo", "/Library/Apple/System",
                 "/opt/homebrew/Cellar", "/opt/homebrew/opt", str(env_root)]
        literals = [self.evaluator, self.box, "/dev/null", "/dev/random", "/dev/urandom",
                    "/private/etc/localtime", "/private/etc/hosts"]
        q = json.dumps
        self.profile = ('(version 1)(deny default)(import "system.sb")(deny network*)(deny file-write*)'
                        '(allow process-exec)(deny process-fork)(allow sysctl-read)(allow process-info* (target self))'
                        '(allow signal (target self))(allow file-read-metadata)(allow file-read* '
                        + " ".join(f"(subpath {q(str(p))})" for p in reads) + " "
                        + " ".join(f"(literal {q(str(p))})" for p in literals)
                        + ')(allow mach-lookup (global-name "com.apple.system.logger"))')

    @staticmethod
    def all_cases(row):
        hidden = row["private_test_cases"]
        if not hidden.lstrip().startswith("["):
            # The dataset stores private cases as zlib-compressed pickle holding one JSON string.
            # Only string opcodes are accepted, so no pickle code is ever executed.
            z = zlib.decompressobj()
            buf = z.decompress(base64.b64decode(hidden, validate=True), 64_000_000)
            assert z.eof and not z.unconsumed_tail and not z.unused_data
            literal = None
            for op, value, _ in pickletools.genops(buf):
                assert op.name in {"PROTO", "FRAME", "BINUNICODE", "BINUNICODE8", "SHORT_BINUNICODE", "MEMOIZE", "STOP"}
                if "UNICODE" in op.name:
                    assert literal is None
                    literal = value
            hidden = literal
        return json.loads(row["public_test_cases"]) + json.loads(hidden)

    def launch(self, code, stdin, extra=()):
        env = {"PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "VECLIB_MAXIMUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        return subprocess.run(["/usr/bin/sandbox-exec", "-p", self.profile, str(self.python), "-I", "-B", "-c", code,
                               str(self.evaluator), *extra], input=stdin, cwd=self.box, capture_output=True,
                              text=True, env=env, timeout=300)

    def score(self, problem, program):
        row = load(self.cases / (problem + ".json"))
        cases = self.all_cases(row)
        if not program.strip():
            return {"scored": True, "pass": False, "reason": "No fenced Python solution", "cases": len(cases)}
        meta = row["metadata"]
        meta = json.loads(meta) if isinstance(meta, str) else meta
        sample = {"input_output": json.dumps({"inputs": [c["input"] for c in cases],
                                              "outputs": [c["output"] for c in cases], "fn_name": meta.get("func_name")})}
        result = self.launch(self.WORKER, json.dumps({"candidate": program, "sample": sample}))
        if result.returncode != 0:
            raise RuntimeError(f"Grader infrastructure exit {result.returncode}: {result.stderr[-380:]}")
        res = json.loads(result.stdout.strip().splitlines()[-1])
        bits = res["bits"]
        return {"scored": True, "pass": len(bits) == len(cases) and all(bits), "cases": len(cases),
                "observed_cases_including_first_failure": len(bits), "passed_before_return": sum(bits),
                "official_error": res["code"]}

    def grade_answer(self, problem, answer, seconds):
        """Pick the Python block that implements the required interface, then score it."""
        choices = answer.get("choices", [])
        if len(choices) != 1 or not answer.get("usage"):
            raise RuntimeError("Missing result or usage")
        reason = choices[0]["finish_reason"]
        reply = choices[0]["message"].get("content") or ""
        blocks = re.findall(r"^```(?:python3?|py)?[ \t]*\n(.*?)^```[ \t]*$", reply, re.I | re.M | re.S)
        meta = load(self.cases / (problem + ".json"))["metadata"]
        method = (json.loads(meta) if isinstance(meta, str) else meta).get("func_name")
        primary, interface = (blocks[0] if blocks else ""), False
        for block in blocks:
            try:
                tree = ast.parse(block)
            except SyntaxError:
                continue
            names = {n.id if isinstance(n, ast.Name) else n.attr for n in ast.walk(tree)
                     if isinstance(n, (ast.Name, ast.Attribute))}
            has_class = any(isinstance(n, ast.ClassDef) and n.name == "Solution" and
                            any(isinstance(m, ast.FunctionDef) and m.name == method for m in n.body) for n in tree.body)
            if (method and has_class) or (not method and names & {"input", "stdin", "open"}
                                          and names & {"print", "stdout", "write"}):
                primary, interface = block, True
                break
        if reason == "length" and not interface:
            result = {"scored": False, "reason": "token allowance reached before a complete solution"}
        else:
            result = self.score(problem, primary)
        result.update(seconds=seconds, usage=answer["usage"], finish=reason,
                      extraction="primary implementation v2", code_blocks=len(blocks))
        return result


def regrade(evidence, grader):
    """Re-grade every saved answer and compare the pass/fail result with the stored grade."""
    evidence = Path(evidence)
    mismatches = []
    for row in load(evidence / "protocol.json")["order"]:
        for arm in ARMS:
            folder = evidence / "attempts" / f"{arm}_{row['id']}"
            fresh = grader.grade_answer(row["id"], load(folder / "answer.json"), load(folder / "receipt.json")["seconds"])
            stored = load(folder / "grade.json")
            same = fresh.get("pass") == stored.get("pass") and fresh.get("scored") == stored.get("scored")
            print(f"{arm} {row['id']}: {'pass' if fresh.get('pass') else 'fail'} {'matches' if same else 'DIFFERS'}")
            if not same:
                mismatches.append((arm, row["id"]))
    if mismatches:
        raise SystemExit(f"Regraded results differ: {mismatches}")


# ---------------------------------------------------------------- report

def label(result):
    if result.get("scored"):
        return "Pass" if result["pass"] else "Fail"
    return "Incomplete" if result.get("finish") == "length" else "Unscored"


def report(evidence):
    evidence = Path(evidence)
    plan = load(evidence / "protocol.json")
    rows = load(evidence / "graded_results.json")

    def totals(arm):
        recorded = [r[arm] for r in rows]
        seconds = [r["seconds"] for r in recorded]
        tokens = sum(r["usage"]["completion_tokens"] for r in recorded)
        count = Counter(label(r) for r in recorded)
        return {"passed": count["Pass"], "failed": count["Fail"], "incomplete": count["Incomplete"],
                "cap_hits": sum(r.get("finish") == "length" for r in recorded), "tokens": tokens,
                "seconds": sum(seconds), "median_seconds": statistics.median(seconds), "rate": tokens / sum(seconds)}

    t = {arm: totals(arm) for arm in ARMS}
    won = [r["case"] for r in rows if label(r["loop"]) == "Pass" and label(r["normal"]) != "Pass"]
    lost = [r["case"] for r in rows if label(r["normal"]) == "Pass" and label(r["loop"]) != "Pass"]
    lines = ["# LiveCodeBench v6, ten problems: normal Qwen4 versus trained two-pass loop", "",
             f"Normal Qwen4 passed **{t['normal']['passed']}/10**; the trained two-pass loop passed "
             f"**{t['loop']['passed']}/10** and took {t['loop']['seconds'] / t['normal']['seconds'] - 1:.0%} longer in total.",
             "", f"Loop-only passes: {', '.join(won) or 'none'}. Normal-only passes: {', '.join(lost) or 'none'}.", "",
             "| Mode | Passed | Failed | Incomplete | Cap hits | Generated tokens | Answer minutes | Tokens per second |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, arm in (("Normal", "normal"), ("Trained two-pass", "loop")):
        x = t[arm]
        lines.append(f"| {name} | {x['passed']}/10 | {x['failed']} | {x['incomplete']} | {x['cap_hits']} | "
                     f"{x['tokens']:,} | {x['seconds'] / 60:.2f} | {x['rate']:.2f} |")
    lines += ["", "| Problem | Difficulty | Normal | Tokens | Seconds | Loop | Tokens | Seconds |",
              "| --- | --- | --- | ---: | ---: | --- | ---: | ---: |"]
    for r in rows:
        cells = []
        for arm in ARMS:
            cells += [label(r[arm]), f"{r[arm]['usage']['completion_tokens']:,}", f"{r[arm]['seconds']:.1f}"]
        lines.append("| " + " | ".join([r["case"], r["difficulty"], *cells]) + " |")
    lines += ["", "## Method", "",
              f"{plan['hardware']}. Same Q8_0 weights and llama.cpp loop build for both arms; context "
              f"{plan['context_tokens']:,}, answer allowance {plan['output_tokens']:,}, high reasoning, seed 42, "
              "temperature 1.0, top-p 0.95, no speculative decoding. The loop arm used two passes with contrast off. "
              "Time is wall time from request to complete reply, including reasoning, excluding model loading.", "",
              "The publisher's reported run used a different runtime (Apple Silicon Metal), 4-bit STQ weights and "
              "multi-token prediction. This test does not reproduce those conditions.", ""]
    out = evidence / "RESULTS.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
