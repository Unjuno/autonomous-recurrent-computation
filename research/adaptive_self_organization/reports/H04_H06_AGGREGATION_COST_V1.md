# H04/H06 aggregation reward and dense wiring-cost proxy v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg:
[`../preregistration/H04_H06_AGGREGATION_COST_V1.md`](../preregistration/H04_H06_AGGREGATION_COST_V1.md);
experiment: [`../experiments/h04_h06_aggregation_cost_v1/README.md`](../experiments/h04_h06_aggregation_cost_v1/README.md);
ledger: [`../HYPOTHESIS_LEDGER.md`](../HYPOTHESIS_LEDGER.md).

## Verdict

**COMPLETE — narrow proxies supported; independent verifier PASS 7/7.** New
learning attempts **48**; cumulative ledger **1,328/2000** (remaining 672).

- **H04:** `H04_CAUSAL_AGGREGATION_SUPPORTED` under the preregistered narrow
  criterion: CAUSAL_AGG 12/12 test pass, median weighted coefficient RMS
  **0.0129** vs BASELINE 0.3482 (~27× lower), with 12/12 vs 12/12 pass.
- **H06 proxy:** `H06_WIRING_PROXY_REDUCED`: MOVE_COST 12/12 pass, median
  mean|W| **0.1043** vs 0.2246 (~54% lower), test mean NMSE 0.000200 vs
  0.000130.

## Frozen design

Width 14, K1 A2, 6000 updates, fresh data seed 2026122800, fresh model seeds
2026122801–2803, 4 families × 3 seeds × 4 arms = 48 runs. Arms: BASELINE;
CAUSAL_AGG (λ=1.0 similarity-weighted coefficient-row penalty using
state-ablation causal profiles q on 256 validation rows refreshed every 500
updates); SHAPE_AGG (same penalty, all s_ij=1); MOVE_COST (μ=0.1 × mean|W|).
Final diagnostics on validation 512 with 12 hidden neurons (excluding readout
12/13): weighted/unweighted coefficient RMS, profile L1 distance, w L1 mass.

## Results

| Arm | Val pass | Test pass | Median test mean NMSE | Median weighted coeff RMS | Median unweighted coeff RMS | Median profile L1 | Median w L1 mass | Median CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE | 12/12 | 12/12 | 0.000130 | 0.3482 | 0.3657 | 0.6629 | 0.2246 | 3.414 |
| CAUSAL_AGG | 12/12 | **12/12** | 0.000391 | **0.0129** | 0.0150 | 0.6886 | 0.2312 | 3.719 |
| SHAPE_AGG | 11/12 | 11/12 | 0.000409 | 0.0071 | 0.0080 | 0.6867 | 0.2313 | 3.523 |
| MOVE_COST | 12/12 | **12/12** | 0.000200 | 0.3534 | 0.3527 | 0.8295 | **0.1043** | 3.313 |

- H04 predeclared criteria: CAUSAL_AGG pass count 12 >= BASELINE 12 (true);
  weighted coeff RMS 0.0129 < BASELINE 0.3482 (true) → SUPPORTED.
- **Nuance:** SHAPE_AGG lowered dispersion even more (0.0071) but failed one
  nonpolynomial run (11/12, seed 2026122801). The special benefit of causal
  weighting over shape-only in this study is at most quality robustness on one
  run, not a large dispersion advantage. Do not overstate causal specificity.
- H06 proxy criteria: MOVE_COST pass count 12 >= 12 (true); median w L1 mass
  0.1043 < 0.2246 (true) → `H06_WIRING_PROXY_REDUCED`. Profile L1 distance
  increased (0.8295 vs 0.6629); task NMSE slightly worse but within gate. This
  only proves a dense wiring-mass penalty reduces mean|W| while retaining task
  pass; it does not operationalize duplicated-circuit vs transported-information
  economics or show circuit sharing.
- Verifier PASS 7/7: pre-run hashes, 97-file archive hash/size, 48-run grid,
  final quality replay max diff 0.0, final diagnostics replay max diff 0.0,
  verdict and ledger recomputation.

## Limits and non-claims

One width (14), one method (K1 A2), four synthetic families, three seeds,
6,000 updates, one CPU/backend. Reward profiles are stop-gradient proxies on
coefficient rows, not circuit-level causal discovery; SHAPE_AGG is nearly as
effective on dispersion; MOVE_COST is an explicit dense wiring-cost proxy, not
a solution to H06's full information-movement-cost problem. No specialist
circuit, basis formation, aggregate-computation, language, Transformer,
inference-efficiency or final-target claim. Any follow-up must be a new
separately preregistered version within remaining 672/2000 attempts.
