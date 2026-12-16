# H14/R10 reward-driven path-optimization proxy v1 — zero-learning preregistration

Status: fixed before running this analysis. Date 2026-12-16 Asia/Tokyo. This is
a **zero-new-learning** re-analysis of the 48 frozen H04/H06 v1 checkpoints
(existing external archive `~/ARC_Library/ARC_AOS_h04_h06_v1`). No training
attempts are added; ledger remains 1,328/2,000 (remaining 672).

## Question and operational proxy

H14/R10 proposes that reward-shaped optimization can reduce needed width or
internal computation at equal accuracy. In the completed H04/H06 study,
`MOVE_COST` added a reward μ=0.1·mean|W| and passed 12/12 test runs with
lower wiring mass. Here we test a narrow consequence: **does the reward-reduced
model use fewer causally effective hidden neurons (width-usage proxy) at equal
test quality?** Width is fixed at 14 and horizon at 6; reduced width/horizon
training is not tested.

## Frozen inputs and protocol

- All 48 final checkpoints and records from `h04_h06_aggregation_cost_v1`
  (arms BASELINE / CAUSAL_AGG / SHAPE_AGG / MOVE_COST; 4 families × 3 fresh
  seeds; width 14, K1 A2). Every checkpoint/dataset hash must match the frozen
  H04 pre-run manifest and archive manifest.
- For each model, on the frozen validation split (512 rows), compute baseline
  output NMSE and, one at a time, state-ablation profiles for the 12 hidden
  neurons (coordinates 0..11; readout 12,13 excluded): zero the neuron state
  after every activation in the 6-step forward; impact per output = NMSE
  increase.
- Metric `mean_impact_j = mean over 3 outputs of impact_j`;
  `p_j = max(mean_impact_j,0) / sum_k max(mean_impact_k,0)` (0 vector if sum 0);
  **effective_neurons = exp(-sum p_j log p_j)** (12 max);
  `top1_share = max p_j`; `active_count = #{j: mean_impact_j >= 0.01 *
  sum_k max(mean_impact_k,0) * (1/12)?}`
  No — report `active_count` as number of hidden neurons with
  `mean_impact_j > 0` only as context; primary endpoint is effective_neurons.
- Quality from records: final test pass (all outputs <=0.01); also extract
  first validation-pass update from stored validation_history (0/1000/3000/
  4000/6000; null if never) as context.
- **Primary verdict:** `H14_PATH_OPTIMIZATION_SUPPORTED` iff
  MOVE_COST final test pass count >= BASELINE final test pass count **and**
  MOVE_COST median effective_neurons < BASELINE median effective_neurons;
  otherwise `H14_PATH_OPTIMIZATION_NOT_SUPPORTED`. All other arms reported as
  context. No threshold changed after outcomes.

## Limits and non-claims

Fixed width 14 and horizon 6; only a causal-ablation effective-neuron/width
proxy and existing L1-wiring reward are analyzed. No new reward designed, no
gate/pruning, no reduced-width/reduced-horizon training, no path-level circuit
measurement. Positive result would be narrow H14/R10 proxy evidence; negative
would not rule out other path-optimization rewards. No specialist-circuit,
basis, language, inference or superiority claim.

## Artifacts

- `src/h14_path_optimization.py`, `src/h14_path_optimization_verify.py`,
  `src/h14_manifest.py`.
- `experiments/h14_path_optimization_v1/`: `result.json`, `models.csv`,
  `h14_manifest.json`, `verification.json`, `README.md`.
- `reports/H14_PATH_OPTIMIZATION_V1.md`.
