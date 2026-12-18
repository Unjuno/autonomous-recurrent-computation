# H06/R05/R12 five-task extension v1 - result report

Date: 2026-12-19 (Asia/Tokyo). Prereg: `../preregistration/H06_FIVETASK_V1.md`; experiment: `../experiments/h06_fivetask_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_FIVETASK_V1_SUPPORTED`** (`H06_PA13_ANY_SUPPORTED`) with the pass-count acquisition rule and all-five-gates primary criterion. Both 2:1 arms passed all five gates on all six seeds (all-five 6/6 vs reference 0/6; combined .00039655/.00015987 vs .36375). Replay-based verifier v3 PASS 6/6 max diff 0.

| Arm | A-E passes | All-5 pass (of 6) | Combined |
|---|---|---|---|
| REPLAY_FIXED_W28 | 6/0/0/0/6 | 0 | .36375 |
| RATIO_2_1_W28 | 6/6/6/6/6 | 6 | .00039655 |
| RATIO_2_1_W56 | 6/6/6/6/6 | 6 | .00015987 |

- Factor analysis (descriptive, n=18): TaskB pass vs combined error Spearman -.818; TaskD vs combined -.818.
- Interpretation: the 2:1 schedule scales to five tasks with every gate passing on every seed; width56 best; pass-count criterion yields formal support. Synthetic five-task proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.
