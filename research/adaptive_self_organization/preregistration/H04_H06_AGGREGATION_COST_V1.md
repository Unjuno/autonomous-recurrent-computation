# H04/H06 causal aggregation reward and dense movement-cost proxy v1 — preregistration

Status: fixed before any training of this version. Date 2026-12-16 Asia/Tokyo.
New separately preregistered version; does not alter prior studies. Bounded
new learning attempts: **48** (global ledger 1,280 -> **1,328/2,000**;
remaining 672).

## Operational definitions (explicitly narrow proxies)

- **H04 causal aggregation reward:** on a fixed validation subset (256 rows)
  every 500 updates, compute each neuron's causal **state-ablation profile**
  `p_j` (3 outputs): zero neuron j's state after every activation in the
  6-step forward and take output NMSE increase. Normalize nonnegative parts
  `q_j = max(p_j,0)/sum max(p_j,0)` (zero vector if sum 0). Pair similarity
  `s_ij = exp(-||q_i - q_j||_1)` (1 for identical/zero profiles). Reward
  penalty `L_causal = lambda * mean_{i<j}[ s_ij * mean_k(c_i,k-c_j,k)^2 ]`,
  lambda=1.0. It rewards making activation-shape rows of causally similar
  neurons closer (aggregation), never shape alone.
- **H04 shape-only control:** same penalty with `s_ij=1` (`SHAPE_AGG`),
  penalizing coefficient-row dispersion without causal weighting.
- **H06 dense movement-cost proxy:** in a fully connected ARC there is no spatial
  graph; we operationally test a **wiring/transmission-cost proxy**
  `C_wire = mean_{i,j}|W_ij|` with reward `L_wire = mu * C_wire`, mu=0.1
  (`MOVE_COST`). This is explicitly a proxy, not a solved definition of
  duplicated-circuit vs transported-information economics; H06 remains only
  narrowly probed.

## Frozen design

- Fresh data seed `2026122800`; fresh model seeds `2026122801..2803`; width 14,
  horizon 6, K1 A2 spline, active outputs 2/4/6, batch 32, 6,000 updates, Adam
  lr 0.001, joint gradient norm clip 1.0 over active gradients, no early stop.
- Four families (`polynomial`, `nonpolynomial`, `recurrent`, `mixed`) × 3
  seeds × 4 arms = **48 runs**:
  - `BASELINE`: task loss only.
  - `CAUSAL_AGG`: task loss + L_causal.
  - `SHAPE_AGG`: task loss + shape-only penalty.
  - `MOVE_COST`: task loss + L_wire.
- Fresh dataset generated like kernel-v1 (raw uniform[-1,1]^2, train 2048 /
  validation 512 / test 2048) stored externally with raw SHA256 in the pre-run
  manifest. Validation NMSE evaluated at 0/1000/3000/4000/6000; final test at
  6000. Pre-run manifest hashes all source/config/prereg and dataset before
  launch; external records/checkpoints are hashed in `archive_manifest.csv`.
- Final diagnostics (post-training, zero learning): for each run reload final
  checkpoint, compute hidden-neuron (excluding readout 12/13, 12 neurons)
  state-ablation profiles on validation 512 rows, normalized L1 profile
  distances, and:
  - `weighted_coeff_rms = sum_{i<j} s_ij * RMS(c_i-c_j) / sum_{i<j} s_ij`
    (primary H04 functional-aggregation metric; `s_ij` from final profiles);
  - `unweighted_coeff_rms = mean_{i<j} RMS(c_i-c_j)`;
  - `w_l1_mass = mean_{i,j}|W_ij|` (H06 proxy metric);
  - final validation/test all-output NMSE gate 0.01.

## Frozen decision rules

- **H04 verdict:** `H04_CAUSAL_AGGREGATION_SUPPORTED` iff CAUSAL_AGG final
  test pass count >= BASELINE final test pass count **and** CAUSAL_AGG median
  `weighted_coeff_rms` < BASELINE median; otherwise
  `H04_CAUSAL_AGGREGATION_NOT_SUPPORTED`. SHAPE_AGG is reported as control.
- **H06 proxy verdict:** `H06_WIRING_PROXY_REDUCED` iff MOVE_COST final test
  pass count >= BASELINE final test pass count **and** MOVE_COST median
  `w_l1_mass` < BASELINE median; otherwise `H06_WIRING_PROXY_NOT_REDUCED`.
  This is not a test of circuit sharing or information-movement economics.
- Per-run success: status `ok`, final val and test all-output NMSE <=0.01.
  All arms/families/seeds reported; no threshold changed after outcomes.

## Limits

One width (14), one base method (K1 A2), four synthetic families, three fresh
seeds, 6,000 updates, one CPU/backend. `CAUSAL_AGG`/`SHAPE_AGG` act on the
learned spline coefficient rows with stop-gradient causal profiles; `MOVE_COST`
penalizes dense L1 weight mass, not measured transport/duplication cost.
Negative or positive outcomes do not establish specialist circuits, basis
formation, language ability, Transformer superiority or final targets. Any
follow-up needs a new separately preregistered version within remaining budget.

## Artifacts

- `src/h04_freeze.py`, `src/h04_runner.py`, `src/h04_archive_manifest.py`,
  `src/h04_verify.py`, config `configs/h04_h06_v1.json`.
- `experiments/h04_h06_aggregation_cost_v1/` outputs, manifest, verification.
- `reports/H04_H06_AGGREGATION_COST_V1.md`.
