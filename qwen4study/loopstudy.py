"""Test 3: 40 LiveCodeBench v6 problems, two seeds, Q8_0 and Q4_K_M, with and without the published trained loop.

Arms (all on the same llama.cpp loop build, one request at a time per GPU):
  q8_t1  Q8_0, normal          q8_t2  Q8_0, two passes        q8_t3  Q8_0, three passes
  q4_t1  Q4_K_M, normal        q4_t2  Q4_K_M, two passes
The loop arms use the official v2.2 loop file, which carries separately trained two-pass and three-pass
adapters. LoopCD is off. Each (arm, problem, seed) is answered once; a failed request is recorded and
retried at most once, and that retry is visible in the evidence.
"""

import hashlib
import json
import math
import os
import random
import re
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from .receipts import digest, load, stamp

SYSTEM = "Solve the programming problem independently. Return a self-contained explanation and an executable Python solution."
TAIL = ("Explain your approach and why it is correct, discuss tricky edge cases and time and space complexity. "
        "Finish with a complete Python implementation in a single fenced code block.")
SLOW = {1: 1.0, 2: 1.35, 3: 2.0}


# ---------------------------------------------------------------- frozen inputs

def prompt(row):
    """The prompt template of Test 1 (it reproduces Test 1's ten frozen requests byte for byte)."""
    iface = ("Required Python interface:\n" + row["starter_code"]) if row["starter_code"].strip() \
        else "Read standard input and write standard output."
    return {"messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": row["question_content"] + "\n\n" + iface + "\n\n" + TAIL}],
            "temperature": 1.0, "top_p": 0.95, "seed": 42, "reasoning_effort": "high", "max_tokens": 8192, "stream": False}


def rebuild(evidence, dataset, out):
    """Re-create every frozen request from test6.jsonl and check it against the protocol's hashes."""
    plan = load(Path(evidence) / "protocol.json")
    raw = Path(dataset).read_bytes()
    if digest(raw) != plan["dataset"]["sha256"]:
        raise ValueError("test6.jsonl differs from the pinned copy")
    rows = {r["question_id"]: r for r in map(json.loads, raw.decode().splitlines()) if r}
    salt = plan["selection_salt"]
    pool = sorted([q for q, r in rows.items() if r["difficulty"] in ("medium", "hard") and q not in plan["publisher_ids"]],
                  key=lambda q: hashlib.sha256((salt + ":" + q).encode()).hexdigest())
    want = plan["publisher_ids"] + pool[:plan["added"]]
    if want != [o["id"] for o in plan["order"]]:
        raise ValueError("Selection rule does not reproduce the frozen problem list")
    out = Path(out); (out / "questions").mkdir(parents=True, exist_ok=True)
    for o in plan["order"]:
        data = json.dumps(prompt(rows[o["id"]]), ensure_ascii=False, indent=1).encode()
        if digest(data) != o["sha256"]:
            raise ValueError("Rebuilt request differs: " + o["id"])
        (out / "questions" / (o["id"] + ".json")).write_bytes(data)
    print(f"Rebuilt and verified {len(want)} frozen requests in {out}")


# ---------------------------------------------------------------- collection (Linux, CUDA)

def _http(port, path, key, body=None, timeout=10):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
        return json.loads(r.read())


def _write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    tmp.rename(path)


def collect(evidence, dest, out, gpus=(0, 1, 2, 3), start_arms=("q8_t1", "q8_t2", "q4_t1", "q4_t2")):
    """Run every job on the given GPUs, one llama-server per GPU. Resume-safe: finished jobs are skipped.

    `dest` is the folder made by scripts/stage_loop_study.sh. Answers go to <out>/<arm>/<problem>_s<seed>/.
    """
    evidence, dest, out = Path(evidence), Path(dest), Path(out)
    plan = load(evidence / "protocol.json")
    s = plan["settings"]
    arms = {a["name"]: a for a in plan["arms"]}
    engine = next(dest.glob("engine/**/llama-server"))
    models = {"q8": str(next(dest.glob("q8/*00001-of-*.gguf"))), "q4": str(next(dest.glob("q4/*00001-of-*.gguf")))}
    key = os.urandom(24).hex()
    keyfile = out / ".apikey"; out.mkdir(parents=True, exist_ok=True)
    keyfile.write_text(key + "\n"); keyfile.chmod(0o600)
    jobs = [(a["name"], o["id"], seed) for pri in ("primary", "secondary") for seed in s["seeds"]
            for a in plan["arms"] if a["priority"] == pri for o in plan["order"]]
    lock, claimed, tries = threading.Lock(), set(), {}

    def folder(j): return out / j[0] / f"{j[1]}_s{j[2]}"
    def open_job(j): return j not in claimed and not (folder(j) / "receipt.json").exists() and tries.get(j, 0) < 2
    def remaining(arm): return sum(1 for j in jobs if j[0] == arm and open_job(j))

    def pick(current):
        with lock:
            if current and remaining(current):
                return current
            pool = [a for a in arms if arms[a]["priority"] == "primary" and remaining(a)] or [a for a in arms if remaining(a)]
            return max(pool, key=lambda a: remaining(a) * SLOW[arms[a]["passes"]]) if pool else None

    def take(arm):
        with lock:
            for j in jobs:
                if j[0] == arm and open_job(j):
                    claimed.add(j); return j

    def serve(gpu, arm):
        a, port = arms[arm], 48920 + gpu
        args = [str(engine), "--model", models[a["quant"]], "--loop-file", str(dest / "looped-qwen4-loop.gguf"),
                "--loop", str(a["passes"]), "--loop-cd", "0", "--host", "127.0.0.1", "--port", str(port),
                "--alias", "qwen4-" + arm, "--ctx-size", str(s["context"]), "--parallel", "1", "--jinja",
                "--n-gpu-layers", "99", "--threads", "4", "--threads-batch", "4", "--cache-ram", "0",
                "--reasoning-format", "deepseek", "--offline", "--no-context-shift", "--timeout", "14400",
                "--api-key-file", str(keyfile)]
        logf = out / "engines" / f"gpu{gpu}_{arm}_{int(time.time())}.log"; logf.parent.mkdir(exist_ok=True)
        env = dict(os.environ, LD_LIBRARY_PATH=str(engine.parent), CUDA_VISIBLE_DEVICES=str(gpu))
        proc = subprocess.Popen(args, stdout=open(logf, "wb"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
        t0 = time.time()
        while True:
            if proc.poll() is not None or time.time() - t0 > 1200:
                raise RuntimeError(f"llama-server did not start on GPU {gpu}")
            try:
                if _http(port, "/health", key, timeout=5).get("status") == "ok": break
            except OSError:
                time.sleep(3)
        props = _http(port, "/props", key)
        m = re.search(r"qwen4exp loop: (\d+) passes over layers \[12, 28\), LoopCD omega ([0-9.]+)", logf.read_text(errors="replace"))
        if (props["default_generation_settings"]["n_ctx"] != s["context"] or props["total_slots"] != 1
                or (int(m.group(1)) if m else 1) != a["passes"] or (m and float(m.group(2)) != 0.0)):
            proc.terminate(); raise RuntimeError("Server readiness differs from the protocol")
        ready = {"gpu": gpu, "arm": arm, "args": args, "loop_line": m.group(0) if m else None, "ready_utc": stamp()}
        return proc, port, ready

    def worker(gpu, arm):
        server = None
        while True:
            arm = pick(arm)
            if arm is None: break
            if server is None or server[3] != arm:
                if server: server[0].terminate(); server[0].wait()
                proc, port, ready = serve(gpu, arm); server = (proc, port, ready, arm)
            job = take(arm)
            if job is None: continue
            f = folder(job); f.mkdir(parents=True, exist_ok=True)
            n = tries.get(job, 0) + 1
            body = json.loads((evidence / "questions" / f"{job[1]}.json").read_bytes())
            body.update(model="qwen4-" + arm, seed=job[2], max_tokens=s["max_tokens"], cache_prompt=False,
                        chat_template_kwargs={"enable_thinking": True})
            _write(f / f"dispatch_{n}.json", {"job": job, "attempt": n, "readiness": server[2], "request": body, "submitted_utc": stamp()})
            t = time.monotonic()
            try:
                reply = _http(server[1], "/v1/chat/completions", key, body, timeout=4 * 3600)
            except Exception as e:
                tries[job] = n
                _write(f / f"error_{n}.json", {"error": repr(e), "utc": stamp()})
                with lock: claimed.discard(job)
                server[0].terminate(); server = None
                continue
            _write(f / "answer.json", reply)
            _write(f / "receipt.json", {"seconds": time.monotonic() - t, "received_utc": stamp(), "attempt": n,
                                        "finish_reason": reply["choices"][0]["finish_reason"], "usage": reply["usage"],
                                        "timings": reply.get("timings"), "gpu": gpu})
            print(f"gpu{gpu} {job}: {reply['usage']['completion_tokens']} tokens", flush=True)
        if server: server[0].terminate()

    threads = [threading.Thread(target=worker, args=(g, a)) for g, a in zip(gpus, start_arms)]
    for t in threads: t.start(); time.sleep(20)
    for t in threads: t.join()
    keyfile.unlink()


# ---------------------------------------------------------------- grading and analysis (macOS)

def grade(evidence, grader):
    """Grade every saved answer under evidence/answers and compare with the stored grade, if any."""
    differs = []
    for f in sorted((Path(evidence) / "answers").glob("*/*")):
        problem = f.name.rsplit("_s", 1)[0]
        fresh = grader.grade_answer(problem, load(f / "answer.json"), load(f / "receipt.json")["seconds"])
        stored = f / "grade.json"
        if stored.exists():
            old = load(stored)
            if (old.get("pass"), old.get("scored")) != (fresh.get("pass"), fresh.get("scored")):
                differs.append(f"{f.parent.name}/{f.name}")
        else:
            _write(stored, fresh)
        print(f.parent.name, f.name, "pass" if fresh.get("pass") else "fail", flush=True)
    if differs:
        raise SystemExit("Regraded results differ: " + ", ".join(differs))


def _passed(g): return bool(g.get("pass"))


def analyze(evidence, boot=20000):
    """Pass rates per setup and paired differences with a 95% range from resampling problems."""
    evidence = Path(evidence)
    plan = load(evidence / "protocol.json")
    ids, seeds = [o["id"] for o in plan["order"]], plan["settings"]["seeds"]
    hard = {o["id"] for o in plan["order"] if o["difficulty"] == "hard"}
    g = {}
    for a in plan["arms"]:
        for q in ids:
            for s in seeds:
                f = evidence / "answers" / a["name"] / f"{q}_s{s}" / "grade.json"
                if f.exists():
                    g[(a["name"], q, s)] = load(f)
    arms = []
    for a in plan["arms"]:
        xs = [v for k, v in g.items() if k[0] == a["name"]]
        if xs:
            arms.append({"arm": a["name"], "answers": len(xs), "passed": sum(map(_passed, xs)),
                         "hard_passed": sum(_passed(v) for k, v in g.items() if k[0] == a["name"] and k[1] in hard),
                         "cap_hits": sum(v.get("finish") == "length" for v in xs),
                         "hours": sum(v["seconds"] for v in xs) / 3600,
                         "tokens": sum(v["usage"]["completion_tokens"] for v in xs)})

    def pair(a, b):
        keys = [(q, s) for q in ids for s in seeds if (a, q, s) in g and (b, q, s) in g]
        if not keys: return None
        win = sum(_passed(g[(a, q, s)]) and not _passed(g[(b, q, s)]) for q, s in keys)
        loss = sum(_passed(g[(b, q, s)]) and not _passed(g[(a, q, s)]) for q, s in keys)
        n = win + loss
        p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(win, loss) + 1)) / 2 ** n) if n else 1.0
        probs = sorted({q for q, _ in keys})
        diff = {q: [_passed(g[(a, q, s)]) - _passed(g[(b, q, s)]) for qq, s in keys if qq == q] for q in probs}
        rng, means = random.Random(7), []
        for _ in range(boot):
            vals = [v for q in (rng.choice(probs) for _ in probs) for v in diff[q]]
            means.append(sum(vals) / len(vals))
        means.sort()
        t = lambda arm: sum(g[(arm, q, s)]["seconds"] for q, s in keys)
        return {"a": a, "b": b, "pairs": len(keys), "a_only": win, "b_only": loss, "sign_test_p": p,
                "diff_pp": 100 * (win - loss) / len(keys), "ci95_pp": [100 * means[int(.025 * boot)], 100 * means[int(.975 * boot)]],
                "time_ratio": t(a) / t(b)}

    comparisons = [("q8_t2", "q8_t1"), ("q8_t3", "q8_t1"), ("q4_t2", "q4_t1"), ("q4_t2", "q8_t1"), ("q4_t1", "q8_t1")]
    return {"arms": arms, "pairs": [p for p in (pair(a, b) for a, b in comparisons) if p]}


def report(evidence):
    """Write RESULTS.md from the saved grades."""
    evidence = Path(evidence)
    r = analyze(evidence)
    names = {"q8_t1": "8-bit, normal", "q8_t2": "8-bit, two passes", "q8_t3": "8-bit, three passes",
             "q4_t1": "4-bit, normal", "q4_t2": "4-bit, two passes"}
    lines = ["# LiveCodeBench v6, 40 problems, two seeds: Qwen4-35B-A3B with and without the trained loop", "",
             "| Setup | Passed | Hard passed | Token-limit stops | Answer hours | Tokens |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for a in r["arms"]:
        lines.append(f"| {names[a['arm']]} | {a['passed']}/{a['answers']} | {a['hard_passed']}/44 | {a['cap_hits']} | {a['hours']:.1f} | {a['tokens']:,} |")
    lines += ["", "| Comparison (first vs second) | Matched answers | First only | Second only | Difference, points | 95% range | Sign test p | Time ratio |",
              "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |"]
    for p in r["pairs"]:
        lines.append(f"| {names[p['a']]} vs {names[p['b']]} | {p['pairs']} | {p['a_only']} | {p['b_only']} | {p['diff_pp']:+.1f} | "
                     f"{p['ci95_pp'][0]:+.1f} to {p['ci95_pp'][1]:+.1f} | {p['sign_test_p']:.3f} | {p['time_ratio']:.2f} |")
    lines += ["", "The 95% range comes from resampling the 40 problems (20,000 draws, seed 7). Answers stopped at the "
              "131,072-token limit count as failures. Times are wall time from request to full reply on one NVIDIA A100 80 GB per setup.", ""]
    (evidence / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    return evidence / "RESULTS.md"
