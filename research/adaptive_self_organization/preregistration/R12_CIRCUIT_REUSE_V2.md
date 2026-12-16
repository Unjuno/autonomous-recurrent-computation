# R12 circuit-level cumulative reuse v2: neuron-impact overlap in partial-sharing checkpoints — preregistration

Status: fixed before analysis. Date 2026-12-17 Asia/Tokyo. New separately
preregistered **zero-new-learning** re-analysis of frozen H06 partial-sharing
v2 checkpoints. New learning attempts **0**; ledger remains **1,919/2,000**
(remaining 81).

## Scope

Prior R12 v1 re-analyzed H08/H09 v1 checkpoints for temporal persistence of
neuron-impact profiles. This v2 prospectively analyzes the 18 frozen
checkpoints of H06 partial-sharing v2 (3 fresh seeds × groups DEDICATED_A/B,
FULL_SHARED, PARTIAL_R1/R2/R4; width14 K1 A2 horizon6, tasks A/B with uniform
task-channel input, validation512). It asks whether physical shared-core models
reuse the same hidden-neuron impact circuits across tasks more than a literal
two-model control, and whether rank2 partial sharing (which narrowly met H06
quality/resource criteria) shows such neuron-level overlap. This is a narrow
ablation-overlap proxy, not complete function equivalence, cumulative
capability, cost savings or broad R12 verification.

## Frozen source and method

- Source external archive `~/ARC_Library/ARC_AOS_h06_partial_sharing_v2`
  created by frozen `h06_partial_sharing_v2`; dataset/records/checkpoints hashes
  rechecked via its 37-entry `archive_manifest.csv` and source manifest.
- Source config: width14, horizon6, active times [1,3,5], hidden neurons0..11,
  gate0.01; model seeds2026126601..6603; source validation split512.
- For each group and seed, reconstruct effective task models exactly:
  - `DEDICATED_PAIR`: model A checkpoint (taskA) and model B checkpoint
    (taskB), index-matched separate-circuit control (same seed initialization,
    different trained models).
  - `FULL_SHARED`: one `(W0,c)` for both taskA/taskB with task-channel input.
  - `PARTIAL_R1/R2/R4`: shared `(W0,c)` and `W_t=W0+U_tV_t` for task t.
- For each task t on its source validation split, compute baseline mean active
  NMSE, then for each hidden neuron j=0..11 set that neuron state to0 after
  every update and compute ablated mean active NMSE. Impact
  `I_t[j]=ablated_nmse - baseline_nmse`; positive profile
  `p_t[j]=max(I_t[j],0)/sum_k max(I_t[k],0)` (uniform zeros if sum0).
- Metrics per seed/group:
  - `profile_overlap = sum_j min(pA_j,pB_j)` (primary circuit co-usage proxy).
  - `shared_neurons_count`: neurons with positive impact and
    `I_t[j] >= 0.01 * sum_k max(I_t[k],0)` in both A and B.
  - `top4_jaccard`: Jaccard overlap of top4 neurons by descending impact
    (ties broken by lower index).
  - `effective_neurons_A/B = exp(entropy(p_t))`, `baseline_nmse_A/B`,
    `top4_indices_A/B`, `mean_positive_impact_A/B`.
- Pre-run manifest hashes prereg/config/scripts/model kernel/core and source
  manifest/archive manifest; independent verifier rehashes all source files,
  replays all per-seed metrics on all18 checkpoints, recomputes criteria,
  verdict and ledger.

## Frozen criteria and verdicts

Primary contrast **PARTIAL_R2 vs DEDICATED_PAIR** across 3 seeds:
- `overlap_improved`: median `profile_overlap(PARTIAL_R2)` >
  median `profile_overlap(DEDICATED_PAIR)`.
- `shared_neurons_not_lower`: median `shared_neurons_count(PARTIAL_R2)` ≥
  median `shared_neurons_count(DEDICATED_PAIR)`.
- `source_task_quality_preserved`: frozen source test pass count for
  PARTIAL_R2 ≥ DEDICATED_PAIR (both are read from source records; expected
  6/6 vs 6/6).
- `R12_CIRCUIT_REUSE_V2_SUPPORTED` iff all three true; else
  `R12_CIRCUIT_REUSE_V2_NOT_SUPPORTED`. Report all groups/seeds and
  exploratory FULL_SHARED/R1/R4 metrics descriptively; no thresholds changed.

## Limits

Zero new learning; post-hoc analysis of one width14 two-task H06 v2 archive,
3 seeds, neuron-index ablation proxies on validation split, synthetic
composite tasks; index-matched dedicated-pair control cannot fully exclude
initialization/coordinate-ordering effects; top4 Jaccard and profile overlap
are proxies, not circuit equivalence; no cumulative multi-stage capability,
cost, biological or broad R12/H08/H09/final-target claim. Remaining81/2000
attempts.

## Artifacts

`src/r12c2_freeze.py`, `src/r12c2_analyze.py`, `src/r12c2_verify.py`,
config `configs/r12_circuit_reuse_v2.json`,
`experiments/r12_circuit_reuse_v2/`, `reports/R12_CIRCUIT_REUSE_V2.md`.
