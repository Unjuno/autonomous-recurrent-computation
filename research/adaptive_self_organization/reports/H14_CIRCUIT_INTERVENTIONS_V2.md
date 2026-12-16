# H14/R10/H04/R12 circuit-level intervention analysis v2 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H14_CIRCUIT_INTERVENTION_V2.md`; experiment: `../experiments/h14_circuit_interventions_v2/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdicts:** `H14_TEMPORAL_PATH_OPTIMIZATION_SUPPORTED` (narrow temporal-boundary proxy); `H04_CIRCUIT_SHARING_NOT_SUPPORTED` (fails shape-only specificity); verifier PASS 6/6; new learning attempts 0; ledger 1,490/2000 (remaining 510).

## Inputs and operations
All 48 frozen H04/H06 v1 checkpoints (4 arms × 4 synthetic families × 3 seeds; width14 K1 A2 horizon6; external archive `~/ARC_Library/ARC_AOS_h04_h06_v1`) and dataset SHA `2127b491ba9a6333bb32b742dd4e3a8d3434d0f87d952e22afcff33ce0744cdc`; all checkpoint/record hashes verified. Validation split 512 rows. Interventions on hidden coordinates 0..11 (readout 12/13 kept):
- Same neuron state-ablation definition as H14 v1 (context replication).
- Per-output neuron-impact profiles `v_k`; `output_profile_overlap_mean = mean pairwise sum_j min(v_kj,v_lj)`; `top3_jaccard_mean`; `shared_neurons_count` at 1% output-sum threshold in ≥2 outputs.
- Temporal-boundary hidden-state knockout after recurrence steps 1–5; `effective_temporal_paths = exp(entropy)` over positive normalized mean impacts.

## Results (medians over 12 models per arm)

| Arm | Test pass | Effective neurons | Output overlap | Top3 Jaccard | Shared neurons | Effective temporal paths | Top1 temporal share |
|---|---:|---:|---:|---:|---:|---:|---:|
| BASELINE | 12/12 | 8.521 | 0.46651 | 0.1667 | 11.0 | 3.9231 | 0.4334 |
| CAUSAL_AGG | 12/12 | 9.584 | 0.47055 | 0.2167 | 10.5 | 3.8844 | 0.4192 |
| SHAPE_AGG | 11/12 | 9.358 | **0.48641** | 0.2333 | 10.0 | 3.8584 | 0.4151 |
| MOVE_COST | 12/12 | **6.7068** | 0.44448 | 0.3000 | 8.0 | **3.7885** | 0.4269 |

- **H14/R10 temporal path verdict:** MOVE_COST pass 12 ≥ BASELINE 12 and median effective temporal paths 3.7885 < BASELINE 3.9231 → `H14_TEMPORAL_PATH_OPTIMIZATION_SUPPORTED`. Paired MOVE_COST/BASELINE temporal-path ratio median 0.9803 (a small ~2% reduction); context effective-neuron ratio median 0.8296 replicates H14 v1. All models kept all 5 temporal boundaries causally positive (active paths 5.0).
- **H04 circuit sharing verdict:** CAUSAL_AGG pass 12 ≥ BASELINE 12 and median overlap 0.47055 > BASELINE 0.46651, but CAUSAL_AGG overlap 0.47055 is **below** SHAPE_AGG 0.48641 → `H04_CIRCUIT_SHARING_NOT_SUPPORTED`. The small causal-over-baseline overlap increase (+0.0040) is not specific to causal weighting; shape-only control produces larger overlap. Paired causal/baseline overlap ratio median 1.0024; causal/shape median 0.9820.
- **R12/H06 context:** within-model output overlap is substantial in all arms, but this is not cumulative cross-task reuse or circuit sharing economics; broad R12 and H06/R05 remain **NOT_VERIFIED**. MOVE_COST has fewer thresholded shared neurons (8 vs 11) and higher top3 Jaccard (0.300 vs 0.167), reported descriptively only.
- Verifier PASS 6/6: version/zero-learning/grid48, source dataset and all 48 checkpoint hashes, independent metric replay max abs diff 0 (≤1e-10), analysis/criteria/verdicts recomputed, 6-file pre-run manifest hashes (prereg, config, analysis script, freeze script, verifier, `arc/core.py` unchanged), final self-check.
- Limits: fixed width14/horizon6, synthetic families, H04 arms only, validation-512 causal probes; temporal-boundary knockout and output-profile overlap are narrow operational proxies, not exhaustive circuit discovery, movement-cost economics, specialist-circuit/basis/language/Transformer/final-target verification. No new learning was performed.
