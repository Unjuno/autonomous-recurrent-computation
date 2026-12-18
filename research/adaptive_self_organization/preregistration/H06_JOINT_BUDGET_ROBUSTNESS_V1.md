# H06/R05/R12 joint-budget robustness v1: does the thin 10K both-gate success replicate? 20K budget, loss normalization, epsilon-gate tolerance, four fresh seeds — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**12** (3 arms ×4 fresh seeds); prior cumulative ledger2,723 -> **2,735**
(no fixed cap).

## Scope

`h06_joint_long_budget_v1` found `H06_JOINT_LONG_BUDGET_V1_SUPPORTED` but thin:
only one of three seeds reached the both-validation gate at 10,000 updates.
This v1 asks whether that is robust on **four fresh seeds**, whether a
**20,000-update** budget improves further, and whether **per-task loss
normalization** helps; it also records **epsilon-gate (0.02/0.05) pass counts
descriptively** without changing the frozen 0.01 criterion. Synthetic proxy
only; no broad H06/R05/R12/H16/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026130800`; model seeds `2026130801..0804`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA order_easy `[0.5u,0.5v,0.25(u+v)]` at read steps2/4/6; TaskB static
  mixer `[[0.9,-0.25,0.15],[0.3,1.0,-0.2],[-0.1,0.2,0.95]]`.
- Plain ARC-style torch core width14, horizon6, fixed readout, task-channel
  input, 196-param W; every update balanced joint with one A and one B
  minibatch; Adam lr0.001, batch32, clip1.0; validation gates for both tasks
  checked every 250 updates; gate 0.01; CPU single thread per run
  (6 parallel workers).
- Arms (3×4=12), per-arm updates:
  - `JOINT_10K`: 10,000 (replication on fresh seeds).
  - `JOINT_20K`: 20,000.
  - `JOINT_10K_LOSS_NORM`: 10,000 with
    `loss=0.5*lossA/sA+0.5*lossB/sB`, `sA=sB=1.0` init, updated after use
    `s←0.9s+0.1*loss`.
- Records: updates run, first both-gate update (censored=budget+1), final
  both-val pass, A/B val/test NMSE/pass/means, combined, epsilon-gate
  (0.02/0.05) both-val flags per task, diagnostics, checkpoint, CPU.

## Frozen criteria and verdicts

- Summary per arm over4 seeds: both-val pass count (max4), first-both-gate
  median, updates run, A/B test pass counts, both-test-pass count, medians
  A/B/combined, median cosAB, overlap, effective neurons/paths, CPU.
- `10K_robust` iff `JOINT_10K` both-val pass count ≥ 2 of 4 (majority) on the
  fresh seeds.
- `JOINT_20K_improved` iff 20K both-test-pass count > 10K AND 20K median
  combined < 10K.
- `LOSS_NORM_improved` iff loss-norm both-test-pass count > 10K AND combined
  median ≤ 10K.
- `H06_JOINT_BUDGET_ROBUSTNESS_V1_SUPPORTED` iff `10K_robust`; else
  `_NOT_SUPPORTED`. Verdicts `H06_JOINT_10K_BUDGET_ROBUST`/`_NOT_ROBUST`,
  `H06RB_JOINT_20K_SUPPORTED`/`_NOT_SUPPORTED`,
  `H06RB_JOINT_10K_LOSS_NORM_SUPPORTED`/`_NOT_SUPPORTED`. Epsilon-gate
  counts reported descriptively only. No threshold changes after outcomes.

## Limits

Synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch
core width14 horizon6 196 params, budgets 10K/20K/10K-loss-norm, 3 arms×4
fresh seeds, 6 parallel CPU workers; single-neuron ablation/boundary and
one-point gradient diagnostics only; verifier replays full training
trajectories including gate checks; no full circuit equivalence,
cumulative-capability proof, language/KV-cache/scaled architecture, biological
validation or economic movement cost; broad H06/R05/R12/H16/final-target
claim NOT_VERIFIED.

## Artifacts

`src/h06rb_freeze.py`, `src/h06rb_runner.py`,
`src/h06rb_archive_manifest.py`, `src/h06rb_verify.py`,
config `configs/h06_joint_budget_robustness_v1.json`,
`experiments/h06_joint_budget_robustness_v1/`,
`reports/H06_JOINT_BUDGET_ROBUSTNESS_V1.md`.
