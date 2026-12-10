# LiveCodeBench v6, ten problems: normal Qwen4 versus trained two-pass loop

Normal Qwen4 passed **9/10**; the trained two-pass loop passed **8/10** and took 37% longer in total.

Loop-only passes: 3750. Normal-only passes: 3783, 3770.

| Mode | Passed | Failed | Incomplete | Cap hits | Generated tokens | Answer minutes | Tokens per second |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 9/10 | 1 | 0 | 0 | 200,622 | 34.21 | 97.75 |
| Trained two-pass | 8/10 | 2 | 0 | 0 | 207,720 | 47.02 | 73.63 |

| Problem | Difficulty | Normal | Tokens | Seconds | Loop | Tokens | Seconds |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| 3750 | medium | Fail | 1,609 | 64.3 | Pass | 1,796 | 24.0 |
| abc388_c | medium | Pass | 2,185 | 21.3 | Pass | 1,505 | 20.1 |
| 3714 | medium | Pass | 8,641 | 88.2 | Pass | 6,364 | 83.9 |
| 3764 | medium | Pass | 2,603 | 25.1 | Pass | 6,369 | 83.8 |
| abc388_e | hard | Pass | 4,220 | 41.2 | Pass | 20,491 | 271.9 |
| abc394_f | hard | Pass | 30,809 | 300.4 | Pass | 16,275 | 215.5 |
| 3697 | hard | Pass | 35,246 | 344.7 | Pass | 26,500 | 352.7 |
| 3751 | medium | Pass | 12,452 | 120.0 | Pass | 16,033 | 212.0 |
| 3783 | hard | Pass | 6,176 | 66.5 | Fail | 10,573 | 139.5 |
| 3770 | hard | Pass | 96,681 | 980.6 | Fail | 101,814 | 1417.7 |

## Method

One NVIDIA A100 80 GB GPU (device 0). Same Q8_0 weights and llama.cpp loop build for both arms; context 163,840, answer allowance 131,072, high reasoning, seed 42, temperature 1.0, top-p 0.95, no speculative decoding. The loop arm used two passes with contrast off. Time is wall time from request to complete reply, including reasoning, excluding model loading.

The publisher's reported run used a different runtime (Apple Silicon Metal), 4-bit STQ weights and multi-token prediction. This test does not reproduce those conditions.
