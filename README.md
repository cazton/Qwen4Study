# Qwen4Study

Does a trained second pass make Qwen4-35B-A3B a better coder? Two paired tests on one NVIDIA A100 80 GB GPU, 40 graded answers, every reply and grade saved.

| Test | Problems | Runtime and weights | Normal | Trained two-pass loop | Answer time, loop vs normal |
|---|---|---|---:|---:|---:|
| 1 | The 10 LiveCodeBench v6 problems from the published loop study | llama.cpp CUDA build with loop support, Q8_0 | **9/10** | **8/10** | 47.0 vs 34.2 min (+37%) |
| 2 | 10 fresh Codeforces problems rated 2200 to 3100 | Strata v0.2.29, Ultra weights and its trained loop adapter | **5/10** | **3/10** | 248.6 vs 153.0 min (+62%) |
| Both | 20 problems | | **14/20** | **11/20** | |

Across the 20 problems, the loop solved 2 that normal missed and missed 5 that normal solved. Test 2 counts are for the unchanged programs compiled as GNU C++17; under the stricter portable C++17 grade they were 1/10 and 0/10 (see below).

These are small samples with one answer per mode per problem. They describe the tested configurations, not every looped model or runtime. The loop's publisher reported 6/10 normal and 10/10 looped on Test 1's problems using a different runtime (Apple Silicon Metal), 4-bit STQ weights and multi-token prediction; those conditions were not reproduced here.

## What "looped" means

Qwen4-35B-A3B has 40 layers. A looped run sends each new token through layers 12 to 27 a second time, so the model does 56 layer visits instead of 40. A small trained adapter decides how the first pass feeds the second. The weights are the same; the model spends more compute per token. The question is whether that extra compute buys correct answers.

## Repository layout

```
qwen4study/            Python package, standard library only (Python 3.11+)
  receipts.py          write-once JSON receipts
  cpp_grader.py        Test 2 grader: Apple Clang, macOS sandbox, 5 s per case
  gnu_check.py         Test 2 supplementary GNU C++17 regrade of the same saved programs
  oracles.py           brute-force counterexamples for two wrong answers
  ladder.py            Test 2 collector, stop rule, regrade and report
  q8.py                Test 1 collector, LiveCodeBench sandbox grader, regrade and report
scripts/               staging and serving on a Linux CUDA host, adapter export
evidence/
  lcb10_llamacpp_q8/        Test 1: protocol, frozen requests, 20 raw answers, receipts, grades
  codeforces_ladder_strata/ Test 2: protocol, frozen requests, 20 raw answers, native traces, grades
```

## Reproduce the grades without a GPU (macOS)

Every saved answer can be re-graded offline. Grading needs macOS because the sandbox uses `sandbox-exec`.

```bash
# Test 2: download the pinned test archives (hash-checked), then regrade
python3 -m qwen4study fetch-ladder-tests
python3 -m qwen4study regrade-ladder                    # portable grade, Apple Clang
python3 -m qwen4study regrade-ladder --compiler gcc     # GNU C++17 (brew install gcc; QWEN4STUDY_GXX overrides the path)
python3 -m qwen4study oracles                           # 780 and 317 exhaustive small cases

# Test 1: fetch the ten reference rows and the pinned official evaluator
python3 -m qwen4study fetch-q8-cases                    # or --dataset path/to/test6.jsonl
git clone https://github.com/LiveCodeBench/LiveCodeBench && git -C LiveCodeBench checkout 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24
python3 -m venv .venv && .venv/bin/pip install numpy
python3 -m qwen4study regrade-q8 --evaluator LiveCodeBench/lcb_runner/evaluation/testing_util.py --python .venv/bin/python
```

Each regrade prints one line per answer and fails if any verdict differs from the saved grade.

## Run the tests yourself (Linux, one 80 GB NVIDIA GPU, CUDA 12)

Test 2, Strata:

```bash
DEST=/opt/qwen4study/strata scripts/stage_strata.sh          # about 57 GB, every file SHA-256 checked
STRATA_API_KEY=$(openssl rand -hex 24) scripts/serve_strata.sh 8080 strata_trace.log
# from another shell, with the same STRATA_API_KEY and the test archives fetched:
python3 -m qwen4study collect-ladder --url http://127.0.0.1:8080 --trace-log strata_trace.log --out runs/ladder
```

One server holds the trained adapter; each request chooses `loop_passes` 1 or 2. Before scoring, the collector runs an ungraded 1, 2, 1 probe: the two one-pass replies must match exactly, the two-pass reply must differ, and no prompt cache may be reused across depths. Every scored reply must also show the requested controls in the engine's own trace.

Test 1, llama.cpp:

```bash
DEST=/opt/qwen4study/llama scripts/stage_llama_q8.sh
python3 scripts/export_two_pass.py <sushi-pack>/loop <looped-qwen4 gguf-add-loop module> /opt/qwen4study/llama/sushi_v1_two_pass.gguf
scripts/serve_llama.sh normal 8081      # collect normal, stop the server, then:
scripts/serve_llama.sh loop 8081
python3 -m qwen4study collect-q8 --normal-url http://127.0.0.1:8081 --out runs/q8     # repeat with --loop-url
```

Then grade offline on a Mac as above. Collection and grading are kept apart so the GPU can be released before grading starts.

## Protocol rules that matter

- **Freeze first.** Problems, prompts, sampling, answer limit, order and stop rule are written down and hashed before the first answer.
- **One answer per mode.** Same prompt, seed 42, temperature 1.0, top-p 0.95, high reasoning, 163,840-token context, 131,072-token answer allowance. Only the pass depth changes.
- **Never retry.** The dispatch is saved before sending. A lost reply stays lost rather than becoming a second chance.
- **Separate the failure kinds.** Output cap, missing program, compile error, time limit, runtime error and wrong answer are recorded separately.
- **Stop rule (Test 2).** Five pairs first; five more only if the pass counts differ by zero or one. After five pairs the portable grade read 1/5 and 0/5, so all ten ran.
- **Alternate who goes first.** In Test 2 the first arm alternates by problem.

## Why Test 2 has two scores

The frozen prompt asked for "portable standard library headers", and the primary grader compiled with Apple Clang. 17 of the 20 saved programs, from both modes, included `<bits/stdc++.h>`, a GNU-only header, so they failed to compile there. The portable score (1/10 stock, 0/10 loop) measures that instruction. The GNU C++17 regrade of the identical saved code (5/10 stock, 3/10 loop) measures whether the algorithm works. Neither score replaced the other, and no answer was regenerated. `evidence/codeforces_ladder_strata/PORTABILITY.md` lists both verdicts for every problem.

For two problems, independent brute-force oracles confirm the wrong answers. On Cycling, the stock program disagreed on 38 of 780 small arrays and the loop program on 487. On Khayyam's Royal Decree, stock disagreed on 0 of 317 small cases and the loop on all 317.

## Limits

- Ten problems per test, one attempt per mode. A single flipped answer moves a score by 10 points.
- Public contest problems may appear in training data.
- Test 1 used a two-pass export of an adapter trained for up to three passes. The export matched the source arrays exactly, but parity with the publisher's runtime was not established.
- Test 2 grading is local and offline against archived cases, not an online judge submission.
- Times are wall time per answer on one GPU and include reasoning tokens. They exclude model loading.

## Sources

- Qwen4-35B-A3B Q8_0 GGUF: [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) at `d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e`
- llama.cpp loop build and converter: [internet-projects/looped-qwen4](https://github.com/internet-projects/looped-qwen4), release `llama-4066b9d-loop4`, converter at `03eae8c97c8d8367b01ac14e0eeb76e4e8946503`
- Loop adapter used in Test 1: [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B), as baked into `beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw`
- Published loop study: [Sushi v1.9.2 blog post, December 5, 2026](https://github.com/beamivalice/sushi)
- Strata runtime: [Niko1221/Strata](https://github.com/Niko1221/Strata) `v0.2.29`; weights and adapter: [strata-engine/Qwen4-35B-A3B-Strata](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) at `be0314cb8e869650794a139c336a62af475ec561`
- Test 1 problems and grader: [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) v6 at `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24`
- Test 2 problems: [Codeforces](https://codeforces.com/problemset); test archives: [QAQAQAQAQ/LiveCodeBench-Pro-Testcase](https://huggingface.co/datasets/QAQAQAQAQ/LiveCodeBench-Pro-Testcase) at `5257736c0a4e30ba0949d41c56a257c323d9c600`

Problem statements and test data belong to their publishers. The frozen requests keep each statement exactly as sent so the prompt hashes can be checked. Test cases are fetched from their sources and are not redistributed here.

## License

Code: MIT. Saved model outputs in `evidence/` are provided for verification.
