"""Test 2: a rising Codeforces difficulty ladder on the Strata runtime, stock versus trained loop.

Ten noninteractive problems, one per 100-point rating tier from 2200 to 3100, were frozen before any
answer was generated. Each problem gets exactly one stock answer (one pass) and one trained-loop answer
(two passes through the middle layers) from the same running server. Only `loop_passes` changes.

Stop rule, fixed before scoring: run five matched pairs; run five more only if the pass counts differ
by zero or one. A lost or ambiguous reply is never retried.
"""

from pathlib import Path
import json
import statistics
import time
import urllib.error
import urllib.request

from .cpp_grader import grade
from .receipts import digest, load, save, stamp

ARMS = {"stock": 1, "trained_loop": 2}
ARCHIVE_URL = "https://huggingface.co/datasets/QAQAQAQAQ/LiveCodeBench-Pro-Testcase/resolve/{rev}/{name}"


# ---------------------------------------------------------------- frozen inputs

def verify_inputs(evidence, archives):
    """Check every frozen question and test archive against the hashes in protocol.json."""
    evidence, archives = Path(evidence), Path(archives)
    protocol = load(evidence / "protocol.json")
    for q in protocol["questions"]:
        record = (evidence / "questions" / (q["id"] + ".json")).read_bytes()
        if digest(record) != q["problem_record_sha256"]:
            raise RuntimeError("Frozen question changed: " + q["id"])
        archive = archives / (q["id"] + ".zip")
        if not archive.is_file() or digest(archive.read_bytes()) != q["test_archive_sha256"]:
            raise RuntimeError(f"Missing or changed test archive {archive}; run fetch-ladder-tests first.")
    return protocol


def fetch_archives(evidence, archives):
    """Download the pinned public test archives and verify each SHA-256 before keeping it."""
    evidence, archives = Path(evidence), Path(archives)
    archives.mkdir(parents=True, exist_ok=True)
    protocol = load(evidence / "protocol.json")
    for q in protocol["questions"]:
        target = archives / (q["id"] + ".zip")
        if target.is_file() and digest(target.read_bytes()) == q["test_archive_sha256"]:
            continue
        with urllib.request.urlopen(q["test_archive_url"], timeout=120) as response:
            data = response.read()
        if digest(data) != q["test_archive_sha256"]:
            raise RuntimeError("Downloaded archive hash mismatch: " + q["id"])
        target.write_bytes(data)
        print("Verified", target.name)


# ---------------------------------------------------------------- live collection

class Strata:
    """Minimal client for a Strata server you started yourself (see scripts/serve_strata.sh)."""

    def __init__(self, url, key, trace_log):
        self.url, self.key, self.trace_log = url.rstrip("/"), key, Path(trace_log)

    def call(self, path, body=None, timeout=8):
        request = urllib.request.Request(self.url + path, data=None if body is None else json.dumps(body).encode(),
                                         headers={"Authorization": "Bearer " + self.key,
                                                  "Content-Type": "application/json"})
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=timeout) as r:
                return json.loads(r.read(40_000_000))
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Strata HTTP {e.code} for {path}: {e.read(2048).decode(errors='replace')}") from None

    def traces(self):
        """Native sampling controls printed by scripts/strata_trace_wrapper.py, one line per generation."""
        if not self.trace_log.exists():
            return []
        rows = self.trace_log.read_text(encoding="utf-8", errors="replace").splitlines()
        return [dict(w.split("=", 1) for w in row.split()[1:] if "=" in w)
                for row in rows if row.startswith("QWEN4_NATIVE_GEN")]


def attest(reply, status, trace, passes):
    """Refuse a reply unless the engine logged exactly the requested controls and pass depth."""
    if reply.get("error") or len(reply.get("choices", [])) != 1:
        raise RuntimeError("Strata did not return one completion choice.")
    choice = reply["choices"][0]
    wanted = {"temperature": "1.0", "top_p": "0.95", "seed": "42", "loop_passes": str(passes)}
    if not trace or any(x != wanted for x in trace):
        raise RuntimeError(f"Native controls are unverified for pass count {passes}: {trace}")
    usage = reply.get("usage") or {}
    if not isinstance(usage.get("completion_tokens"), int) or usage["completion_tokens"] <= 0:
        raise RuntimeError("Completion did not include positive token usage.")
    timings = reply.get("timings") or status.get("last_timings") or {}
    cached = max(timings.get("cache_n") or 0, (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
    return {"finish": choice["finish_reason"], "answer": choice["message"].get("content") or "",
            "reasoning": choice["message"].get("reasoning_content") or "", "usage": usage, "timings": timings, "native_gen": trace, "cached_tokens": cached}


def probe(server, evidence, parameters):
    """Ungraded off/on/off check: stock must repeat exactly, the loop must differ, nothing reused."""
    test = {**parameters, "max_tokens": 192, "messages": [{"role": "user", "content":
            "Explain in three short sentences why a heap and a balanced search tree are different. "
            "End with the word VERIFY."}]}
    before, results = len(server.traces()), []
    for passes in (1, 2, 1):
        reply = server.call("/v1/chat/completions", {**test, "loop_passes": passes}, timeout=90)
        latest = server.traces()
        results.append(attest(reply, server.call("/v1/status"), latest[before:], passes))
        before = len(latest)
    pairs = [(r["answer"], r["reasoning"]) for r in results]
    record = {"probe": test, "request_modes": [1, 2, 1], "results": results,
              "stock_repeat_matches": pairs[0] == pairs[2], "trained_loop_differs": pairs[0] != pairs[1],
              "no_mode_switch_prefix_reuse": all(not r["cached_tokens"] for r in results[1:]), "utc": stamp()}
    save(Path(evidence) / "native_pass_probe.json", record)
    if not all(record[k] for k in ("stock_repeat_matches", "trained_loop_differs", "no_mode_switch_prefix_reuse")):
        raise RuntimeError("The pass probe did not show repeatable, isolated one-pass and two-pass modes.")


def order(question):
    """Stock answers first on odd display numbers; the first arm alternates by question."""
    return tuple(ARMS) if question["display_number"] % 2 else tuple(reversed(ARMS))


def collect(server, evidence, archives):
    """Collect, save and grade one answer per arm per question under the frozen stop rule."""
    evidence = Path(evidence)
    protocol = verify_inputs(evidence, archives)
    probe(server, evidence, protocol["request_parameters"])
    harvest = evidence / "attempts"
    harvest.mkdir(mode=0o700)
    results, traces = [], len(server.traces())
    for q in protocol["questions"]:
        frozen = load(evidence / "questions" / (q["id"] + ".json"))
        pair = {}
        for arm in order(q):
            passes = ARMS[arm]
            folder = harvest / f"{q['display_number']:02d}_{q['id']}_{arm}"
            folder.mkdir(mode=0o700)
            request = {**frozen["request"], "loop_passes": passes}
            # The dispatch is written before sending, so a lost reply stays visible and is never re-sent.
            save(folder / "dispatch.json", {"utc": stamp(), "arm": arm, "problem": q, "request": request})
            start = time.monotonic()
            reply = server.call("/v1/chat/completions", request, timeout=10800)
            wall = time.monotonic() - start
            save(folder / "response.json", reply)
            latest = server.traces()
            checked = attest(reply, server.call("/v1/status"), latest[traces:], passes)
            traces = len(latest)
            if pair and checked["cached_tokens"]:
                raise RuntimeError("Unexpected prompt reuse across pass depths within a pair.")
            inference = {"pass_mode": passes, "answer_elapsed_seconds": round(wall, 3),
                         **{k: checked[k] for k in ("finish", "usage", "timings", "native_gen", "cached_tokens")}}
            save(folder / "inference.json", inference)
            judged = grade(Path(archives) / (q["id"] + ".zip"), frozen["provenance"]["samples"],
                           q["archive_cases"], checked["answer"], checked["finish"])
            save(folder / "grade.json", judged)
            pair[arm] = {**inference, **judged}
            print(f"#{q['display_number']} {q['id']} {arm}: {judged['verdict']}, "
                  f"{checked['usage']['completion_tokens']} tokens in {wall:.0f} s", flush=True)
        results.append({"question": q, "arms": pair})
        if len(results) == 5:
            counts = {a: sum(r["arms"][a]["pass"] for r in results) for a in ARMS}
            extend = abs(counts["stock"] - counts["trained_loop"]) <= 1
            save(evidence / "stage_one_decision.json", {"pass_counts": counts, "extend": extend, "utc": stamp()})
            if not extend:
                break
    summary = summarize(results)
    save(evidence / "paired_results.json", summary)
    return summary


def summarize(results):
    groups = {arm: [p["arms"][arm] for p in results] for arm in ARMS}

    def rate(rows):
        values = [r["timings"].get("predicted_per_second") for r in rows]
        values = [v for v in values if isinstance(v, (int, float)) and v > 0]
        return statistics.median(values) if values else None

    def totals(rows):
        return {"passes": sum(r["pass"] for r in rows), "questions": len(rows),
                "total_completion_tokens": sum(r["usage"]["completion_tokens"] for r in rows),
                "total_generation_wall_seconds": round(sum(r["answer_elapsed_seconds"] for r in rows), 3),
                "median_completion_tokens": statistics.median(r["usage"]["completion_tokens"] for r in rows),
                "median_generation_wall_seconds": statistics.median(r["answer_elapsed_seconds"] for r in rows),
                "median_engine_decode_tokens_per_second": rate(rows)}

    return {"utc": stamp(), "matched_pairs": len(results), "arms": {a: totals(groups[a]) for a in ARMS},
            "first_stock_failure": next((r["question"]["id"] for r in results if not r["arms"]["stock"]["pass"]), None),
            "loop_fixes": [r["question"]["id"] for r in results
                           if not r["arms"]["stock"]["pass"] and r["arms"]["trained_loop"]["pass"]],
            "loop_regressions": [r["question"]["id"] for r in results
                                 if r["arms"]["stock"]["pass"] and not r["arms"]["trained_loop"]["pass"]],
            "results": results}


# ---------------------------------------------------------------- offline reproduction

def regrade(evidence, archives, compiler="clang"):
    """Re-grade every saved answer and compare with the stored verdict. No model is called."""
    from .gnu_check import gcc_grader, regrade_pair
    evidence = Path(evidence)
    protocol = verify_inputs(evidence, archives)
    rows = []
    for q in protocol["questions"]:
        if compiler == "gcc":
            verdicts = {a: r["verdict"] for a, r in regrade_pair(evidence, archives, q).items()}
            stored = load(evidence / "gnu_check" / f"q{q['display_number']:02d}_gnu_cpp_sensitivity.json")
            expected = {a: r["verdict"] for a, r in stored["gnu_grades_of_unchanged_code"].items()}
        else:
            frozen = load(evidence / "questions" / (q["id"] + ".json"))
            verdicts, expected = {}, {}
            for arm in ARMS:
                folder = evidence / "attempts" / f"{q['display_number']:02d}_{q['id']}_{arm}"
                choice = load(folder / "response.json")["choices"][0]
                verdicts[arm] = grade(Path(archives) / (q["id"] + ".zip"), frozen["provenance"]["samples"],
                                      q["archive_cases"], choice["message"].get("content") or "",
                                      choice["finish_reason"])["verdict"]
                expected[arm] = load(folder / "grade.json")["verdict"]
        rows.append((q["display_number"], q["id"], verdicts, verdicts == expected))
        print(f"#{q['display_number']} {q['id']}: {verdicts} {'matches' if verdicts == expected else 'DIFFERS'}")
    if not all(ok for *_, ok in rows):
        raise SystemExit("At least one regraded verdict differs from the saved evidence.")
    return rows


def report(evidence):
    """Render RESULTS.md for the ladder from saved evidence, with both grading views."""
    evidence = Path(evidence)
    r = load(evidence / "paired_results.json")
    c = load(evidence / "portability_summary.json")
    decision = load(evidence / "stage_one_decision.json")
    assets = load(evidence / "runtime_assets.json")
    n, g, arms = r["matched_pairs"], c["adjusted_pass_counts"], r["arms"]
    label = lambda v: v.replace("_", " ")
    by_id = {row["question"]["id"]: row["question"] for row in r["results"]}
    named = lambda ids: ", ".join(f"#{by_id[i]['display_number']} {by_id[i]['name']}" for i in ids) or "none"
    lines = ["# Codeforces difficulty ladder: stock versus trained two-pass loop", "",
             f"With every saved program compiled as GNU C++17, stock passed **{g['stock']}/{n}** and the trained "
             f"two-pass loop passed **{g['trained_loop']}/{n}**. Under the stricter portable C++17 grade the counts "
             f"were {arms['stock']['passes']}/{n} and {arms['trained_loop']['passes']}/{n}, because many working "
             "programs used the GNU-only header `<bits/stdc++.h>`.", "",
             f"Loop-only passes: {named(c['loop_fixes'])}. Stock-only passes: {named(c['loop_regressions'])}.", "",
             "| No. | Problem | Rating | GNU stock | GNU loop | Portable stock | Portable loop | "
             "Stock tokens / min | Loop tokens / min |", "|---:|---|---:|---|---|---|---|---:|---:|"]
    for pair, adjusted in zip(r["results"], c["pairs"]):
        q, a, v = pair["question"], pair["arms"], adjusted["verdicts"]
        cost = lambda x: f"{x['usage']['completion_tokens']:,} / {x['answer_elapsed_seconds'] / 60:.1f}"
        lines.append(f"| {q['display_number']} | [{q['id']}, {q['name']}]({q['problem_url']}) | {q['rating']} | "
                     f"{label(v['stock'])} | {label(v['trained_loop'])} | {label(a['stock']['verdict'])} | "
                     f"{label(a['trained_loop']['verdict'])} | {cost(a['stock'])} | {cost(a['trained_loop'])} |")
    pre = decision["pass_counts"]
    lines += ["", "## Cost", "", "| Mode | Completion tokens | Answer minutes | Median decode tokens/s |",
              "|---|---:|---:|---:|"]
    for arm, name in (("stock", "Stock"), ("trained_loop", "Trained two-pass")):
        x = arms[arm]
        lines.append(f"| {name} | {x['total_completion_tokens']:,} | {x['total_generation_wall_seconds'] / 60:.1f} | "
                     f"{x['median_engine_decode_tokens_per_second']:.1f} |")
    lines += ["", "## Method", "",
              f"Runtime: Strata `{assets['strata_tag']}` (`{assets['commit']}`), weights and trained loop adapter at "
              f"model revision `{assets['weights_revision']}`, one NVIDIA A100 80 GB. Both arms: high reasoning, seed 42, "
              "temperature 1.0, top-p 0.95, 163,840-token context, 131,072-token answer allowance, drafting off. "
              "One answer per arm per question; the first arm alternated by question.", "",
              f"The first five pairs scored {pre['stock']}/5 and {pre['trained_loop']}/5 on the portable grade, so the "
              "frozen stop rule ran five more pairs. Grading was local and offline against every published example and "
              "archived case, with a five-second limit per case. It is not an online Codeforces submission.", "",
              "Public contest problems may appear in a model's training data. One attempt per mode and one problem per "
              "rating tier make this a small sample. See PORTABILITY.md for the per-question compiler comparison and "
              "the independent counterexamples.", ""]
    out = evidence / "RESULTS.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
