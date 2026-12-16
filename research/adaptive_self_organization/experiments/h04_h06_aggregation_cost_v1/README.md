# H04/H06 aggregation reward and dense wiring-cost proxy v1

Status: **COMPLETE — H04 `H04_CAUSAL_AGGREGATION_SUPPORTED` (narrow proxy);
H06 `H06_WIRING_PROXY_REDUCED` (proxy only); verifier PASS 7/7.** New learning
attempts: **48**; cumulative ledger **1,328/2000** (remaining 672).

- [analysis.json](analysis.json), [runs.csv](runs.csv), [runner.log](runner.log)
- [h04_manifest.json](h04_manifest.json): pre-run 8 text hashes + dataset SHA256 `2127b491…`
- [archive_manifest.csv](archive_manifest.csv): 97 files / 834,333 bytes (dataset, 48 records, 48 checkpoints)
- [verification.json](verification.json): independent verifier PASS 7/7
- Prereg: [`../../preregistration/H04_H06_AGGREGATION_COST_V1.md`](../../preregistration/H04_H06_AGGREGATION_COST_V1.md)
- Report: [`../../reports/H04_H06_AGGREGATION_COST_V1.md`](../../reports/H04_H06_AGGREGATION_COST_V1.md)

## Design

Width 14, K1 A2, 6000 updates, fresh data seed 2026122800, model seeds
2026122801–2803, 4 families × 3 seeds × 4 arms = 48 runs:

- `BASELINE`: task loss.
- `CAUSAL_AGG`: task loss + λ=1.0 × similarity-weighted coefficient-row
  variance, where similarity `s_ij = exp(-||q_i-q_j||_1)` comes from neuron
  state-ablation causal profiles q on 256 validation rows, refreshed every
  500 updates (stop-gradient profiles).
- `SHAPE_AGG`: same penalty with all pair similarities = 1 (shape-only control).
- `MOVE_COST`: task loss + μ=0.1 × mean|W_ij| (dense wiring/transmission-cost
  proxy; not a solved H06 definition).

## Results

| Arm | Test pass | Median test mean NMSE | Median weighted coeff RMS | Median w L1 mass | CPU s |
|---|---:|---:|---:|---:|---:|
| BASELINE | 12/12 | 0.000130 | 0.3482 | 0.2246 | 3.414 |
| CAUSAL_AGG | **12/12** | 0.000391 | **0.0129** | 0.2312 | 3.719 |
| SHAPE_AGG | 11/12 | 0.000409 | 0.0071 | 0.2313 | 3.523 |
| MOVE_COST | **12/12** | 0.000200 | 0.3534 | **0.1043** | 3.313 |

- H04 criterion met: CAUSAL_AGG pass count >= BASELINE and median weighted
  coefficient RMS 0.0129 < 0.3482 (≈27× lower). **Important nuance:**
  SHAPE_AGG achieved even lower dispersion (0.0071) but failed one
  nonpolynomial run (11/12), while CAUSAL_AGG passed 12/12. This is a narrow
  proxy result; it does not show specialist circuits or true functional
  equivalence.
- H06 proxy criterion met: MOVE_COST pass 12/12 and median mean|W| 0.1043 <
  0.2246 (≈54% lower), with slightly higher median test NMSE (0.000200 vs
  0.000130). Functional profile L1 distance increased (0.829 vs 0.663).
  This is only a dense wiring-cost proxy; circuit sharing vs duplication/movement
  economics remains unverified.
- Independent verifier PASS 7/7: hashes, 48-run grid, final val/test NMSE
  replay max diff 0.0, final diagnostics replay max diff 0.0, analysis/verdict/
  ledger recomputation.

## Limits

Width 14, K1 A2, synthetic families, 3 seeds, 6000 updates, one CPU/backend.
Reward profiles are stop-gradient state-ablation proxies; shape-only control
is nearly as effective in dispersion and failed only one run; no specialist
circuit, basis formation, language, Transformer or final-target claim.
