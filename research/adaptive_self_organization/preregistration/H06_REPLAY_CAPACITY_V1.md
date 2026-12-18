# H06/R05/R12 replay-buffer capacity and task-weighted ratio v1 — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. Bounded new learning
attempts **18** (6 arms ×3 fresh seeds); prior cumulative ledger2,902 ->
**2,920**. User-authorized no-fixed-cap phase.

Provenance note: the frozen v25 manifest's text_files list inherited the v12
prereg path (`H06_REPLAY_RATIO_V1.md`) because lowercase name replacement did
not match the uppercase filename; this document is the actual v25 prereg and is
committed. Frozen files are unchanged.

## Scope

v12 showed a monotone replay A/B tradeoff with best combined at ratio r=1, but
did not vary replay-buffer capacity. This v1 fixes replay ratio1 and sweeps
buffer sizes {64,256,1024,2048} (first N TaskA train samples) plus one
task-weighted loss arm `(1/3)A+(2/3)B`, testing whether capacity matters and
whether task weighting improves the combined outcome. Synthetic proxy only;
no broad H06/R05/R12/H16/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026132000`; model seeds `2026132001..2003`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA order_easy `[0.5u,0.5v,0.25(u+v)]` at read steps2/4/6; TaskB static
  mixer `[[0.9,0.25,-0.1],[-0.2,0.95,0.2],[0.15,-0.3,1.05]]`.
- Plain ARC-style torch core width14, horizon6, fixed readout, task-channel
  input, 308-param (W,c); Phase1 TaskA 3,000 updates, Phase2 TaskB 2,500
  updates (10 blocks ×250). Replay arms draw one TaskA minibatch per update
  from the first N samples of the A train set; `B_WEIGHTED` uses loss
  `(1/3)*A + (2/3)*B` with no replay. Adam lr0.001, batch32, clip1.0, gate
  all3 outputs NMSE≤0.01 per task, CPU single thread per run (9 parallel
  workers).
- Arms (6×3=18): `NO_REPLAY` (reference), `BUFFER_64`, `BUFFER_256`,
  `BUFFER_1024`, `BUFFER_2048`, `B_WEIGHTED`.
- Records: final A/B val/test NMSE/pass/means, combined, both pass,
  diagnostics (cosAB, principal angle, proj, overlap, effective neurons,
  rank), action traces, checkpoints, CPU.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B test pass counts, both pass, medians A/B/
  combined test means, cosAB, overlap, effective neurons, CPU.
- For each arm vs `NO_REPLAY`: retention (A median< and pass≥), acquisition
  (B median≤ and pass≥), composite (both-pass≥ and combined<);
  `arm_supported` iff all three; verdicts `H06RP_{ARM}_SUPPORTED`/
  `_NOT_SUPPORTED`.
- `buffer_monotone` iff A medians are nonincreasing 64→256→1024→2048.
- `capacity_matters` iff `BUFFER_2048` supported AND its median combined <
  `BUFFER_64`.
- `b_weighted_better` iff `B_WEIGHTED` median combined < `BUFFER_2048`.
- `H06_REPLAY_CAPACITY_V1_SUPPORTED` iff capacity_matters; overall verdict.
  Verdicts `H06_BUFFER_CAPACITY_MONOTONE`/`_NOT_MONOTONE`,
  `H06_BUFFER_CAPACITY_MATTERS`/`_NO_EFFECT`,
  `H06_B_WEIGHTED_BETTER`/`_NOT_BETTER`. No threshold changes after outcomes.

## Limits

Synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch
core width14 horizon6 308 params, 5,500 updates per run, buffer sizes
64/256/1024/2048 at replay ratio1 plus one B-weighted arm, 6 arms×3 fresh
seeds, 9 parallel CPU workers, probe-state MDP; verifier replays evaluation
episodes and diagnostics only; stored-data replay assumed free; single-neuron
ablation/boundary and one-point gradient diagnostics only; no full circuit
equivalence, cumulative-capability proof, language/KV-cache/scaled
architecture, biological validation or economic movement cost; broad
H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06rp_freeze.py`, `src/h06rp_runner.py`,
`src/h06rp_archive_manifest.py`, `src/h06rp_verify.py`,
config `configs/h06_replay_capacity_v1.json`,
`experiments/h06_replay_capacity_v1/`,
`reports/H06_REPLAY_CAPACITY_V1.md`.
