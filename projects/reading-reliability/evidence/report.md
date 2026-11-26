# Simulated oral-reading reliability audit

500 synthetic clip records from 125 simulated speakers across five language labels.

**Release decision — review**

| Scope | Clips | Speakers | WCPM MAE [95% interval] | Miscue recall | Onsets ≤100 ms | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| All recordings | 500 | 125 | 0.86 [0.65, 1.10] | 80.7% | 89.7% | pass |
| en | 100 | 25 | 0.27 [0.18, 0.37] | 92.9% | 97.3% | pass |
| hi | 100 | 25 | 0.18 [0.10, 0.26] | 93.6% | 97.0% | pass |
| mr | 100 | 25 | 3.46 [3.17, 3.78] | 47.3% | 60.7% | review |
| ta | 100 | 25 | 0.19 [0.11, 0.29] | 96.0% | 97.3% | pass |
| te | 100 | 25 | 0.22 [0.12, 0.32] | 92.5% | 96.3% | pass |
| en / classroom | 50 | 25 | 0.19 [0.09, 0.30] | 95.5% | 98.0% | pass |
| en / quiet | 50 | 25 | 0.35 [0.20, 0.50] | 90.4% | 96.7% | pass |
| hi / classroom | 50 | 25 | 0.13 [0.05, 0.23] | 94.1% | 96.0% | pass |
| hi / quiet | 50 | 25 | 0.23 [0.09, 0.35] | 93.0% | 98.0% | pass |
| mr / classroom | 50 | 25 | 6.76 [6.22, 7.31] | 26.1% | 22.7% | review |
| mr / quiet | 50 | 25 | 0.16 [0.05, 0.29] | 94.9% | 98.7% | pass |
| ta / classroom | 50 | 25 | 0.19 [0.08, 0.32] | 95.6% | 96.7% | pass |
| ta / quiet | 50 | 25 | 0.19 [0.07, 0.30] | 96.4% | 98.0% | pass |
| te / classroom | 50 | 25 | 0.23 [0.12, 0.34] | 92.0% | 94.0% | pass |
| te / quiet | 50 | 25 | 0.20 [0.05, 0.42] | 92.9% | 98.7% | pass |

## Interpretation

The reviewer agreement check had a mean absolute discrepancy of 0.16 WCPM and 96.3% event recall against the reference.

The accompanying JSON includes per-event precision, recall and F1, all subgroup scores, paired score bias, and the reason for each held slice.
