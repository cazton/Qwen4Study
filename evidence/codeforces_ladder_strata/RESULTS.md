# Codeforces difficulty ladder: stock versus trained two-pass loop

With every saved program compiled as GNU C++17, stock passed **5/10** and the trained two-pass loop passed **3/10**. Under the stricter portable C++17 grade the counts were 1/10 and 0/10, because many working programs used the GNU-only header `<bits/stdc++.h>`.

Loop-only passes: #16 Deterministic Heap (Hard Version). Stock-only passes: #12 Khayyam's Royal Decree (Easy Version), #13 Wish Upon a Satellite (Easy Version), #14 Chips on a Line.

| No. | Problem | Rating | GNU stock | GNU loop | Portable stock | Portable loop | Stock tokens / min | Loop tokens / min |
|---:|---|---:|---|---|---|---|---:|---:|
| 9 | [2025E, Card Game](https://codeforces.com/problemset/problem/2025/E) | 2200 | pass | pass | pass | compile error | 59,092 / 12.0 | 44,098 / 12.8 |
| 10 | [2107F1, Cycling (Easy Version)](https://codeforces.com/problemset/problem/2107/F1) | 2300 | wrong answer | wrong answer | compile error | compile error | 99,180 / 17.7 | 98,965 / 29.2 |
| 11 | [2109E, Binary String Wowee](https://codeforces.com/problemset/problem/2109/E) | 2400 | pass | pass | compile error | compile error | 80,326 / 14.3 | 31,347 / 9.1 |
| 12 | [2034F1, Khayyam's Royal Decree (Easy Version)](https://codeforces.com/problemset/problem/2034/F1) | 2500 | pass | wrong answer | compile error | compile error | 69,238 / 12.3 | 99,667 / 29.4 |
| 13 | [2084G1, Wish Upon a Satellite (Easy Version)](https://codeforces.com/problemset/problem/2084/G1) | 2600 | pass | wrong answer | compile error | compile error | 48,673 / 8.6 | 99,400 / 29.3 |
| 14 | [1997F, Chips on a Line](https://codeforces.com/problemset/problem/1997/F) | 2700 | pass | compile error | compile error | compile error | 89,676 / 16.0 | 80,564 / 23.8 |
| 15 | [2003F, Turtle and Three Sequences](https://codeforces.com/problemset/problem/2003/F) | 2800 | missing single cpp solution | time limit | missing single cpp solution | compile error | 103,851 / 18.6 | 100,193 / 29.5 |
| 16 | [2001E2, Deterministic Heap (Hard Version)](https://codeforces.com/problemset/problem/2001/E2) | 2900 | compile error | pass | compile error | compile error | 99,932 / 17.7 | 89,625 / 26.4 |
| 17 | [2018F2, Speedbreaker Counting (Medium Version)](https://codeforces.com/problemset/problem/2018/F2) | 3000 | compile error | wrong answer | compile error | compile error | 99,913 / 17.8 | 99,359 / 29.2 |
| 18 | [2046D, For the Emperor!](https://codeforces.com/problemset/problem/2046/D) | 3100 | wrong answer | compile error | compile error | compile error | 100,805 / 18.1 | 100,531 / 29.8 |

## Cost

| Mode | Completion tokens | Answer minutes | Median decode tokens/s |
|---|---:|---:|---:|
| Stock | 850,686 | 153.0 | 93.8 |
| Trained two-pass | 843,749 | 248.6 | 56.6 |

## Method

Runtime: Strata `v0.2.29` (`3f72fa282604d2405e00a73c928c5076bc0c0df0`), weights and trained loop adapter at model revision `be0314cb8e869650794a139c336a62af475ec561`, one NVIDIA A100 80 GB. Both arms: high reasoning, seed 42, temperature 1.0, top-p 0.95, 163,840-token context, 131,072-token answer allowance, drafting off. One answer per arm per question; the first arm alternated by question.

The first five pairs scored 1/5 and 0/5 on the portable grade, so the frozen stop rule ran five more pairs. Grading was local and offline against every published example and archived case, with a five-second limit per case. It is not an online Codeforces submission.

Public contest problems may appear in a model's training data. One attempt per mode and one problem per rating tier make this a small sample. See PORTABILITY.md for the per-question compiler comparison and the independent counterexamples.
