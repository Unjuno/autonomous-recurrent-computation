# H14/R10/H04/R12 circuit-level intervention analysis v2

Status: **COMPLETE — `H14_TEMPORAL_PATH_OPTIMIZATION_SUPPORTED` (narrow temporal-boundary proxy); `H04_CIRCUIT_SHARING_NOT_SUPPORTED` (fails shape-only control specificity); verifier PASS 6/6.** Zero new learning attempts; ledger remains **1,490/2000** (remaining 510).

Re-analysis of all 48 frozen H04/H06 v1 checkpoints (arms BASELINE/CAUSAL_AGG/SHAPE_AGG/MOVE_COST × 4 synthetic families × 3 seeds; width14 K1 A2 horizon6; validation512; source dataset SHA `2127b491…`, all 48 checkpoint hashes verified). New interventions: neuron state ablation (context, replicates H14 v1 effective neurons), per-output neuron-impact profiles for within-model multi-output circuit overlap, and temporal-boundary hidden-state knockout after recurrence steps1–5.

Key medians:
- BASELINE: pass 12/12; effective neurons 8.521; output overlap 0.4665; top3 Jaccard 0.1667; shared neurons 11; effective temporal paths 3.9231.
- CAUSAL_AGG: pass 12/12; effective neurons 9.584; output overlap 0.47055; top3 Jaccard 0.2167; shared neurons 10.5; temporal paths 3.8844.
- SHAPE_AGG: pass 11/12; effective neurons 9.358; output overlap **0.48641** (higher than CAUSAL_AGG); top3 Jaccard 0.2333; shared 10; temporal 3.8584.
- MOVE_COST: pass 12/12; effective neurons **6.7068**; output overlap 0.4445; top3 Jaccard 0.300; shared 8; temporal paths **3.7885**.

Verdicts: H14 temporal criterion met (MOVE_COST pass≥BASELINE and 3.7885<3.9231; paired ratio median 0.9803, small ~2% effect); H04 circuit-sharing criterion failed because CAUSAL_AGG overlap 0.47055 < SHAPE_AGG 0.48641 even though slightly > BASELINE 0.46651. R12 cumulative circuit reuse is **not** tested by this within-model overlap metric and remains NOT_VERIFIED; H06/R05 movement-cost/circuit sharing remains NOT_VERIFIED. Verifier PASS 6/6 (version/grid48, source dataset+checkpoint hashes, replay max diff 0, analysis/verdicts recomputed, 6-file manifest hashes). Limits: fixed width14/horizon6, synthetic families, validation-512 causal probes; narrow proxies only; no exhaustive circuit discovery, specialist-circuit/basis/language/Transformer/final-target claim.
