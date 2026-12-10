# Compiler sensitivity

## Introduction

This addendum distinguishes the portable C++17 requirement from the algorithm's result on the same tests. Both original responses were checked with the same GNU C++17 compiler for 10 of 10 pairs. The table displays the frozen verdicts first and the supplementary verdicts to their right. This check did not generate a second answer.

In this supplementary view, stock passed 5/10 and the loop passed 3/10. The benchmark's original stop rule used the frozen grades.

| No. | Problem | Portable stock | Portable loop | GNU stock | GNU loop |
|---:|---|---|---|---|---|
| 9 | 2025E, Card Game | pass | compile error | pass | pass |
| 10 | 2107F1, Cycling (Easy Version) | compile error | compile error | wrong answer | wrong answer |
| 11 | 2109E, Binary String Wowee | compile error | compile error | pass | pass |
| 12 | 2034F1, Khayyam's Royal Decree (Easy Version) | compile error | compile error | pass | wrong answer |
| 13 | 2084G1, Wish Upon a Satellite (Easy Version) | compile error | compile error | pass | wrong answer |
| 14 | 1997F, Chips on a Line | compile error | compile error | pass | compile error |
| 15 | 2003F, Turtle and Three Sequences | missing single cpp solution | compile error | missing single cpp solution | time limit |
| 16 | 2001E2, Deterministic Heap (Hard Version) | compile error | compile error | compile error | pass |
| 17 | 2018F2, Speedbreaker Counting (Medium Version) | compile error | compile error | compile error | wrong answer |
| 18 | 2046D, For the Emperor! | compile error | compile error | wrong answer | compile error |

## Cycling counterexamples

An independent shortest-path oracle tested 780 arrays. The stock program disagreed on 38 and the loop program disagreed on 487. The oracle enumerates every legal pass and swap and takes the cheapest route.

Stock: for agility values [1, 5, 4], the minimum is 7; the program returned 8.

Loop: for agility values [1, 3], the minimum is 4; the program returned 3.

## Khayyam counterexamples

An independent exhaustive oracle checked 317 small cases. Stock disagreed on 0; the loop disagreed on 317. With one ruby, one sapphire and no scrolls, the total is always three. The loop returned the field representation of three halves.

## Multiple submissions on Turtle and Three Sequences

Stock returned 4 complete C++ blocks for a single-program request. The separate GCC check of the last unchanged program scored wrong answer. The earlier alternatives were not scored.

The alternate compiler was still a local macOS build. A passed GNU check is evidence on these archived cases; it is not an online Codeforces submission.
