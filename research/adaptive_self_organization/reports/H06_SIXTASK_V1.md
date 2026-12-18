# H06/R05/R12 six-task extension v1 - result report

Date: 2026-12-19 (Asia/Tokyo). Prereg: `../preregistration/H06_SIXTASK_V1.md`; experiment: `../experiments/h06_sixtask_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_SIXTASK_V1_SUPPORTED`** (`H06_PA14_ANY_SUPPORTED`) with the pass-count acquisition rule primary. Both 2:1 arms passed all six gates on all six seeds (all-six 6/6 vs reference 0/6; combined .00024175/.00015204 vs .22442). Parallel replay-based verifier v2 PASS 6/6 max diff 0.

| Arm | A-F passes | All-6 pass (of 6) | Combined |
|---|---|---|---|
| REPLAY_FIXED_W28 | 6/0/0/0/0/6 | 0 | .22442 |
| RATIO_2_1_W28 | 6/6/6/6/6/6 | 6 | .00024175 |
| RATIO_2_1_W56 | 6/6/6/6/6/6 | 6 | .00015204 |

- Factor analysis (descriptive, n=18): TaskB pass vs combined -0.818; TaskD pass vs combined -0.818.
- Interpretation: the 2:1 schedule scales to six tasks with every gate passing on every seed; width56 best. The pass-count criterion makes this formally supported. Still a synthetic six-task proxy; broad H06/R05/R12/H16/final targets NOT_VERIFIED.
