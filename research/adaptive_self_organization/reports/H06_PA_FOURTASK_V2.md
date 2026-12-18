# H06/R05/R12 four-task extension v2 - result report

Date: 2026-12-19 (Asia/Tokyo). Prereg: `../preregistration/H06_PA_FOURTASK_V2.md`; experiment: `../experiments/h06_pa_fourtask_v2/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_PA_FOURTASK_V1_NOT_SUPPORTED`** under the frozen criteria (inherited label; per-arm `H06G11_*`), with the strongest substantive result in the series: both 2:1 ratio arms passed all four task gates on all six seeds (all-four 6/6 vs reference 0/6; combined .00047122 (W28) / .00029615 (W56) vs .24777), while the fixed-replay reference learned only A and D. TaskD pass counts were equal (6/6) but the frozen acquisition rule uses the TaskD median (.0005178/.00038417 vs reference .0002426), so acquisition was marked false. Replay-based verifier v2 PASS 6/6 max diff 4.4e-16.

Six seeds (2026133101-3106 / data 2026133200 for the corrected config), four tasks A->B->C->D at 2,000 updates each, ratio 2:1 with oldest-task doubling, widths 28/56.

| Arm | A pass | B pass | C pass | D pass | All-4 pass | Combined |
|---|---:|---:|---:|---:|---:|---:|
| REPLAY_FIXED_W28 | 6/6 | 0/6 | 0/6 | 6/6 | 0/6 | .24777 |
| RATIO_2_1_W28 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | .00047122 |
| RATIO_2_1_W56 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | .00029615 |

- Interpretation: the 2:1 replay schedule solves all four tasks on every seed, extending the three-task result; width56 is better. The single blocking criterion is again the TaskD-median acquisition rule, a documented criterion-design issue (pass counts are equal and all gates pass). Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.
