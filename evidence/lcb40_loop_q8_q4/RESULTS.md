# LiveCodeBench v6, 40 problems, two seeds: Qwen4-35B-A3B with and without the trained loop

| Setup | Passed | Hard passed | Token-limit stops | Answer hours | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8-bit, normal | 61/80 | 32/44 | 3 | 7.3 | 2,577,541 |
| 8-bit, two passes | 56/80 | 25/44 | 7 | 11.2 | 2,883,153 |
| 4-bit, normal | 60/80 | 28/44 | 5 | 7.8 | 2,764,161 |
| 4-bit, two passes | 57/80 | 28/44 | 7 | 10.2 | 2,628,843 |
| 8-bit, three passes | 53/80 | 24/44 | 6 | 12.9 | 2,661,879 |

| Comparison (first vs second) | Matched answers | First only | Second only | Difference, points | 95% range | Sign test p | Time ratio |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 8-bit, two passes vs 8-bit, normal | 80 | 6 | 11 | -6.2 | -16.2 to +3.8 | 0.332 | 1.54 |
| 8-bit, three passes vs 8-bit, normal | 80 | 7 | 15 | -10.0 | -21.2 to +1.2 | 0.134 | 1.77 |
| 4-bit, two passes vs 4-bit, normal | 80 | 5 | 8 | -3.8 | -12.5 to +5.0 | 0.581 | 1.31 |
| 4-bit, two passes vs 8-bit, normal | 80 | 6 | 10 | -5.0 | -13.8 to +2.5 | 0.454 | 1.39 |
| 4-bit, normal vs 8-bit, normal | 80 | 7 | 8 | -1.2 | -10.0 to +7.5 | 1.000 | 1.06 |

The 95% range comes from resampling the 40 problems (20,000 draws, seed 7). Answers stopped at the 131,072-token limit count as failures. Times are wall time from request to full reply on one NVIDIA A100 80 GB per setup.
