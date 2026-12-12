"""Command line: python -m qwen4study <command> [options]. Run with --help for details."""

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LADDER = ROOT / "evidence" / "codeforces_ladder_strata"
Q8 = ROOT / "evidence" / "lcb10_llamacpp_q8"
LOOP = ROOT / "evidence" / "lcb40_loop_q8_q4"
CACHE = ROOT / "cache"


def main():
    parser = argparse.ArgumentParser(prog="qwen4study", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("fetch-ladder-tests", help="Download and hash-check the Codeforces test archives.")
    p = sub.add_parser("regrade-ladder", help="Re-grade the 20 saved ladder answers offline (macOS).")
    p.add_argument("--compiler", choices=("clang", "gcc"), default="clang")
    sub.add_parser("oracles", help="Reproduce the brute-force counterexample counts (macOS, GCC).")
    sub.add_parser("report-ladder", help="Rewrite evidence/codeforces_ladder_strata/RESULTS.md.")
    p = sub.add_parser("collect-ladder", help="Run the ladder against a Strata server you started.")
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--trace-log", required=True, help="Server log written by scripts/serve_strata.sh.")
    p.add_argument("--out", required=True, help="New evidence folder (protocol and questions are copied in).")

    p = sub.add_parser("fetch-q8-cases", help="Extract and hash-check the ten LiveCodeBench reference rows.")
    p.add_argument("--dataset", help="Local copy of LiveCodeBench code_generation_lite test6.jsonl.")
    p = sub.add_parser("regrade-q8", help="Re-grade the 20 saved LiveCodeBench answers offline (macOS).")
    p.add_argument("--evaluator", required=True, help="LiveCodeBench lcb_runner/evaluation/testing_util.py")
    p.add_argument("--python", required=True, help="Interpreter with numpy, for example .venv/bin/python")
    sub.add_parser("report-q8", help="Rewrite evidence/lcb10_llamacpp_q8/RESULTS.md.")
    p = sub.add_parser("collect-q8", help="Run Test 1 against llama-server instances you started.")
    p.add_argument("--normal-url")
    p.add_argument("--loop-url")
    p.add_argument("--out", required=True)

    p = sub.add_parser("fetch-loop-cases", help="Extract the 40 LiveCodeBench rows for Test 3 and re-create its frozen requests.")
    p.add_argument("--dataset", required=True, help="Local copy of LiveCodeBench code_generation_lite test6.jsonl.")
    p = sub.add_parser("regrade-loop", help="Re-grade the 400 saved Test 3 answers offline (macOS).")
    p.add_argument("--evaluator", required=True, help="LiveCodeBench lcb_runner/evaluation/testing_util.py")
    p.add_argument("--python", required=True, help="Interpreter with numpy, for example .venv/bin/python")
    sub.add_parser("report-loop", help="Rewrite evidence/lcb40_loop_q8_q4/RESULTS.md.")
    p = sub.add_parser("collect-loop", help="Run Test 3 on a Linux host with NVIDIA GPUs (one server per GPU).")
    p.add_argument("--dest", required=True, help="Folder staged by scripts/stage_loop_study.sh")
    p.add_argument("--out", required=True, help="New folder for the answers")
    p.add_argument("--gpus", default="0,1,2,3")

    args = parser.parse_args()
    archives = CACHE / "ladder_tests"

    if args.command == "fetch-ladder-tests":
        from .ladder import fetch_archives
        fetch_archives(LADDER, archives)
    elif args.command == "regrade-ladder":
        from .ladder import regrade
        regrade(LADDER, archives, args.compiler)
    elif args.command == "oracles":
        from .oracles import verify
        print(verify(LADDER))
    elif args.command == "report-ladder":
        from .ladder import report
        print(report(LADDER))
    elif args.command == "collect-ladder":
        import shutil
        from .ladder import Strata, collect
        out = Path(args.out)
        out.mkdir(parents=True)
        shutil.copyfile(LADDER / "protocol.json", out / "protocol.json")
        shutil.copytree(LADDER / "questions", out / "questions")
        server = Strata(args.url, os.environ["STRATA_API_KEY"], args.trace_log)
        print(collect(server, out, archives)["arms"])
    elif args.command == "fetch-q8-cases":
        from .q8 import fetch_cases
        fetch_cases(Q8, CACHE / "lcb_cases", args.dataset)
    elif args.command == "regrade-q8":
        import tempfile
        from .q8 import Grader, regrade
        with tempfile.TemporaryDirectory(prefix="qwen4_lcb_") as box:
            regrade(Q8, Grader(args.evaluator, args.python, CACHE / "lcb_cases", Path(box) / "work"))
    elif args.command == "report-q8":
        from .q8 import report
        print(report(Q8))
    elif args.command == "collect-q8":
        import shutil
        from .q8 import collect
        out = Path(args.out)
        out.mkdir(parents=True)
        for name in ("protocol.json", "reference_case_index.json"):
            shutil.copyfile(Q8 / name, out / name)
        shutil.copytree(Q8 / "questions", out / "questions")
        urls = {k: v for k, v in (("normal", args.normal_url), ("loop", args.loop_url)) if v}
        collect(out, urls, os.environ.get("LLAMA_API_KEY", ""))
    elif args.command == "fetch-loop-cases":
        import json
        from .loopstudy import rebuild
        rebuild(LOOP, args.dataset, CACHE / "loop_rebuilt")
        want = {o["id"] for o in json.loads((LOOP / "protocol.json").read_text())["order"]}
        out = CACHE / "lcb_cases"; out.mkdir(parents=True, exist_ok=True)
        for line in open(args.dataset, encoding="utf-8"):
            row = json.loads(line)
            if row["question_id"] in want:
                (out / (row["question_id"] + ".json")).write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {len(want)} reference rows to {out}")
    elif args.command == "regrade-loop":
        import tempfile
        from .q8 import Grader
        from .loopstudy import grade
        with tempfile.TemporaryDirectory(prefix="qwen4_loop_") as box:
            grade(LOOP, Grader(args.evaluator, args.python, CACHE / "lcb_cases", Path(box) / "work"))
    elif args.command == "report-loop":
        from .loopstudy import report
        print(report(LOOP))
    elif args.command == "collect-loop":
        from .loopstudy import collect
        gpus = [int(x) for x in args.gpus.split(",")]
        collect(LOOP, args.dest, args.out, gpus, ("q8_t1", "q8_t2", "q4_t1", "q4_t2")[:len(gpus)])


if __name__ == "__main__":
    main()
