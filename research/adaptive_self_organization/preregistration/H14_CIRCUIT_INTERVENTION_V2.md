# H14/R10/H04/R12 circuit-level intervention analysis v2 — zero-learning preregistration

Status: fixed before running this analysis. Date 2026-12-16 Asia/Tokyo.
Zero new learning attempts; ledger remains 1,490/2,000 (remaining 510). This
re-analyzes the 48 frozen H04/H06 v1 checkpoints in the existing external
archive `~/ARC_Library/ARC_AOS_h04_h06_v1` without training, editing frozen
files, or modifying source records/checkpoints. It is separate from H14 v1
(which measured neuron state-ablation effective neurons): here we perform new
temporal-boundary and per-output circuit interventions.

## Scope and operational definitions

Inputs: all 48 final checkpoints from `h04_h06_aggregation_cost_v1` (arms
BASELINE / CAUSAL_AGG / SHAPE_AGG / MOVE_COST; 4 families polynomial,
nonpolynomial, recurrent, mixed; 3 seeds; width14 K1 A2 horizon6). Every
checkpoint/dataset hash must match the frozen H04 pre-run/archive manifests.

All interventions are on the frozen validation split (512 rows), with per-
family train-variance inverse normalization as in H04/H14; hidden coordinates
are 0..11 (readout coordinates 12,13 excluded). Baseline output NMSE per output
k=0,1,2 (`base_k`) and mean baseline are computed first.

1. **Neuron state-ablation profiles (context, same definition as H14 v1):**
   zero hidden neuron j's state after every activation across all 6 steps;
   impact `I[j,k] = NMSE_k(ablate j) - base_k`; overall `mean_impact_j=mean_k I[j,k]`;
   positive parts normalized give `effective_neurons` (`exp` entropy) and
   `top1_neuron_share`. Reported for context/replication.
2. **Multi-output circuit sharing (H04/R12 narrow within-model proxy):**
   for each output k, form profile `v_k` over the 12 hidden neurons from
   positive parts `max(I[:,k],0)` normalized to sum1 (zero vector if sum0).
   `output_profile_overlap_mean = mean over pairs k<l of sum_j min(v_kj,v_lj)`
   (1 identical, 0 disjoint). `top3_jaccard_mean` = mean pairwise Jaccard of
   top-3 neurons per output profile (empty if profile zero).
   `shared_neurons_count` = number of hidden neurons j with
   `I[j,k] >= 0.01 * sum_m max(I[m,k],0)` and `I[j,k] > 0` in at least two of
   the three outputs (zero if an output sum is zero).
   This measures within-model multi-output circuit overlap only; it is **not**
   cumulative cross-task reuse (broad R12 remains NOT_VERIFIED).
3. **Temporal boundary path knockout (H14/R10 path-level proxy):**
   for each boundary t=0..4 (after recurrence step t=0..4, i.e. after updates
   1..5), zero hidden coordinates 0..11 at that boundary only (readout
   coordinates 12,13 kept; normal dynamics elsewhere), continue to step6.
   Impact `T[t,k] = NMSE_k(knockout t) - base_k`;
   `m_t = mean_k T[t,k]`; positive parts normalized give
   `effective_temporal_paths = exp(-sum q_t log q_t)` (max5),
   `top1_temporal_share = max q_t`, `active_positive_temporal_paths = #{t: m_t>0}`.

Quality uses frozen records: final test pass (all outputs <=0.01 at update
6000) and final test mean NMSE.

## Frozen decision rules

- **H04 circuit sharing verdict:** `H04_CIRCUIT_SHARING_SUPPORTED` iff
  CAUSAL_AGG final test pass count >= BASELINE final test pass count AND
  CAUSAL_AGG median `output_profile_overlap_mean` > BASELINE median AND
  CAUSAL_AGG median `output_profile_overlap_mean` > SHAPE_AGG median; else
  `H04_CIRCUIT_SHARING_NOT_SUPPORTED`.
- **H14/R10 temporal path verdict:** `H14_TEMPORAL_PATH_OPTIMIZATION_SUPPORTED`
  iff MOVE_COST final test pass count >= BASELINE final test pass count AND
  MOVE_COST median `effective_temporal_paths` < BASELINE median; else
  `H14_TEMPORAL_PATH_OPTIMIZATION_NOT_SUPPORTED`.
- Report all arms, paired ratios, neuron/temporal/sharing metrics and failures;
  no thresholds changed after results. No new learning attempts.

## Limits

Fixed width14, horizon6, one base kernel, synthetic families, validation-512
interventions, existing H04 arms. Temporal boundary knockout and output-profile
overlap are operational causal probes, not exhaustive path/circuit discovery
or a test of duplicated-circuit vs transported-information economics. Broad
H04 circuit-level aggregation, H14/R10 path optimization, H06/R05 movement-cost
sharing and R12 cumulative reuse remain NOT_VERIFIED. No specialist-circuit,
basis, language, Transformer or final-target claim.

## Artifacts

`src/h14c_circuit_interventions.py`, `src/h14c_freeze.py`,
`src/h14c_verify.py`, config `configs/h14_circuit_interventions_v2.json`,
`experiments/h14_circuit_interventions_v2/`,
`reports/H14_CIRCUIT_INTERVENTIONS_V2.md`.
