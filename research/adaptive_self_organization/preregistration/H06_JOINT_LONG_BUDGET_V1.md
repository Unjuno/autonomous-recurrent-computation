# H06/R05/R12 joint long-budget training and gate-aware stopping v1 (follow-up to P1) — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**12** (4 arms ×3 fresh seeds); prior cumulative ledger2,711 -> **2,723**
(no fixed cap).

## Scope

v10 (P1 test) found joint balanced training cut combined error ~160× and
aligned task gradients, but did not reach both strict gates within 5,000
updates. This v1 asks whether that near-miss is a **budget** or
**optimization** limitation: it compares the 5,000-update joint reference with
10,000 updates, 10,000 updates with gate-aware early stopping, and 10,000
updates at half learning rate, on the same circuit/tasks with fresh data and
seeds. Synthetic proxy only; no broad H06/R05/R12/H16/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026130700`; model seeds `2026130701..0703`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA order_easy `[0.5u,0.5v,0.25(u+v)]` at read steps2/4/6; TaskB static
  mixer `[[0.85,0.3,-0.2],[-0.35,1.0,0.25],[0.2,-0.15,0.9]]`.
- Plain ARC-style torch core width14, horizon6, fixed readout, task-channel
  input, 196-param W; every update is balanced joint `0.5*lossA+0.5*lossB`
  with one A and one B minibatch; Adam, batch32, clip1.0, gate all3 outputs
  NMSE≤0.01 per task; CPU single thread per run (6 parallel workers).
  Validation gate for both tasks checked every 250 updates.
- Arms (4×3=12), per-arm updates/lr:
  - `JOINT_5K`: 5,000 updates, lr0.001 (reference; matches v10 budget).
  - `JOINT_10K`: 10,000 updates, lr0.001.
  - `JOINT_GATE_STOP`: up to 10,000 updates, lr0.001, stop at the first
    250-update boundary where BOTH validation task gates pass (censored at
    10,000 if never).
  - `JOINT_10K_LR_HALF`: 10,000 updates, lr0.0005.
- Records: updates run, first both-gate update (censored = arm updates+1),
  final both-validation-pass, final A/B validation/test NMSE/pass/means,
  combined test mean, diagnostics (cosAB, principal angle, proj, ablation
  overlap, effective neurons/paths, w_l1_mass, rank), checkpoint hash, CPU.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: both-val-pass count, first-both-gate median,
  median updates run, A/B test pass counts, both-test-pass count, medians
  A/B/combined test means, median cosAB, overlap, effective neurons/paths,
  CPU.
- `long_budget_improved` iff `JOINT_10K` both-test-pass count >
  `JOINT_5K` AND `JOINT_10K` median combined < `JOINT_5K`.
- `gate_stop_efficient` iff `JOINT_GATE_STOP` median updates run < 10,000
  AND its both-val-pass count ≥ `JOINT_10K` AND combined median ≤
  `JOINT_10K`.
- `half_lr_not_worse` iff `JOINT_10K_LR_HALF` both-val-pass count ≥
  `JOINT_10K` AND combined median ≤ `JOINT_10K`.
- `H06_JOINT_LONG_BUDGET_V1_SUPPORTED` iff `long_budget_improved`; else
  `_NOT_SUPPORTED`. Per-arm verdicts `H06JL_{ARM}_SUPPORTED`/
  `_NOT_SUPPORTED` (budget_supported = both-pass superior AND combined lower
  vs `JOINT_5K`). Gate-stop and half-lr verdicts reported as
  `H06_JOINT_GATE_STOP_EFFICIENT`/`_NOT_EFFICIENT` and
  `H06_JOINT_HALF_LR_NOT_WORSE`/`_WORSE`. No threshold changes after
  outcomes.

## Limits

Synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch
core width14 horizon6 196 params, per-arm budgets 5,000/10,000/10,000-gate-
stop/10,000-half-lr, 4 arms×3 fresh seeds, 6 parallel CPU workers; single-
neuron ablation/boundary and one-point gradient diagnostics only; verifier
replays full training trajectories including gate checks; no full circuit
equivalence, cumulative-capability proof, language/KV-cache/scaled
architecture, biological validation or economic movement cost; broad
H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06jl_freeze.py`, `src/h06jl_runner.py`,
`src/h06jl_archive_manifest.py`, `src/h06jl_verify.py`,
config `configs/h06_joint_long_budget_v1.json`,
`experiments/h06_joint_long_budget_v1/`,
`reports/H06_JOINT_LONG_BUDGET_V1.md`.
