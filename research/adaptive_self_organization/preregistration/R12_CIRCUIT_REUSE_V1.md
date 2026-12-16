# R12 circuit-level cumulative-reuse intervention v1 — zero-learning preregistration

Status: fixed before running this analysis. Date 2026-12-16 Asia/Tokyo.
Zero new learning attempts; ledger remains 1,568/2,000 (remaining 432).

## Scope

H09 found that hand-specified basis pretraining improved Stage-B composite
quality at equal Stage-B budget, while basis retention collapsed and
equal-total-budget advantage disappeared. This zero-learning intervention
re-analyzes the 9 frozen checkpoints from `h08_h09_basis_composite_v1`
(external archive `~/ARC_Library/ARC_AOS_h08_h09_v1`; 3 fresh seeds) to test
whether **Stage-A-important hidden neurons causally persist/reused in Stage-B
composite computation** in `stageB_pretrain` more than in `stageB_scratch` at
equal Stage-B update 3000. It is a narrow circuit-reuse probe, not a full
solution of cumulative computation capability; broad R12 remains
NOT_VERIFIED regardless of outcome.

## Frozen inputs and operational definitions

- All 9 frozen checkpoints/records and source dataset from
  `h08_h09_basis_composite_v1`; verify raw SHA256 against source pre-run and
  archive manifests. Width14 K1 A2 horizon6; validation512 rows; active
  outputs 2/4/6; hidden neurons0..11 (readout12/13 excluded). Basis/composite
  train-variance inverse normalization.
- **Stage-A circuit importance (per seed):** load `stageA_basis` checkpoint;
  on basis validation, compute per-hidden-neuron state-ablation impacts
  `I_A[j,k]` (zero neuron j state after every activation across all 6 steps;
  impact = output NMSE_k after ablation - baseline NMSE_k), mean impact
  `m_A[j]=mean_k I_A[j,k]`. Define `S_A` = top4 hidden neurons by descending
  `m_A` (stable ties), `L_A` = bottom4 hidden neurons ascending `m_A`;
  `q_A[j]=max(m_A[j],0)/sum_m max(m_A[m],0)` (zero vector if sum0).
- **Stage-B evaluation (per seed):** for each checkpoint
  - `pretrain`: `stageB_pretrain` final (StageB 3000 updates),
  - `scratch3000`: `stageB_scratch` snapshot `w_3000,c_3000` (equal StageB
    3000 updates),
  - `scratch6000`: `stageB_scratch` final (6000 updates, descriptive),
  evaluate on composite validation: baseline NMSE; per-neuron impacts
  `I_B[j,k]`, `m_B[j]`, normalized profile `q_B`; top4 `S_B`.
  Set ablations: zero all hidden neurons in `S_A` after every activation
  across all 6 steps, or all in `L_A`. Define
  `impact_top4 = mean_k(NMSE_k(ablate S_A) - baseline_k)`,
  `impact_bottom4 = mean_k(NMSE_k(ablate L_A) - baseline_k)`,
  `specificity = impact_top4 - impact_bottom4`,
  `profile_overlap = sum_j min(q_A[j],q_B[j])`,
  `top4_jaccard = |S_A∩S_B| / |S_A∪S_B|`.
- Source quality from records: stageB_pretrain final_test_pass; scratch
  captured-at-3000 test_pass and final6000 test_pass.

## Frozen decision rule

Compute paired per-seed differences `delta_X = X_pretrain - X_scratch3000`
for X = specificity, profile_overlap, top4_jaccard.
`R12_CIRCUIT_REUSE_SUPPORTED` iff all:
1. `stageB_pretrain` final test pass count >= `stageB_scratch` captured-at-3000
   test pass count;
2. median `delta_specificity > 0` and at least 2/3 seeds have `delta > 0`;
3. median `delta_profile_overlap > 0` and at least 2/3 seeds have `delta > 0`;
4. median `delta_top4_jaccard > 0` and at least 2/3 seeds have `delta > 0`.
Otherwise `R12_CIRCUIT_REUSE_NOT_SUPPORTED`. Report all raw/paired metrics,
scratch6000 descriptive metrics and all failures; no threshold changes.

## Limits

Zero-learning reanalysis of 9 checkpoints, 3 seeds, fixed width14/horizon6,
validation512 neuron set-ablation/profile proxies. It tests persistence/causal
importance of Stage-A-important neuron indices under Stage-B pretraining vs
scratch; it does not prove full function-level sharing, circuit equivalence,
cross-task cost savings, or cumulative capability; broad H08/H09/R12/final
targets remain NOT_VERIFIED.

## Artifacts

`src/r12c_freeze.py`, `src/r12c_circuit_reuse.py`, `src/r12c_verify.py`,
config `configs/r12_circuit_reuse_v1.json`,
`experiments/r12_circuit_reuse_v1/`, `reports/R12_CIRCUIT_REUSE_V1.md`.
