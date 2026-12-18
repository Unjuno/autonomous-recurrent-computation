# H06/R05/R12 joint multi-task upper bound vs sequential learning v1 (test of first-principles prediction P1) — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**15** (5 arms ×3 fresh seeds); prior cumulative ledger2,651 -> **2,666**
(no fixed cap).

## Scope (first-principles note P1, `notes/FIRST_PRINCIPLES_2026_12_18.md`)

The note predicts (P1) that balanced joint multi-task training should reach
both task gates on most seeds, unlike sequential training, because forgetting
is subspace competition for a shared solution rather than lack of task
modules. This v1 tests P1 directly on the same ARC-style circuit and the same
two tasks used in v7–v9 (order_easy TaskA + static quadratic TaskB), and
records per-task gradient alignment at the final weights alongside losses.
Fresh data/seeds; synthetic proxy only; no broad H06/R05/R12/H16/final-target
claim.

## Frozen model and protocol

- Fresh data seed `2026130300`; model seeds `2026130301..0303`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Shared basis `b=[.5u²,.5v²,.5uv]`; mixers
  TaskA `[[0.95,0.15,-0.25],[-0.2,0.9,0.3],[0.25,-0.15,1.0]]` (order_easy
  targets `[0.5u,0.5v,0.25(u+v)]` at read steps2/4/6),
  TaskB `[[0.9,-0.3,0.2],[0.35,1.0,0.1],[-0.2,0.25,0.95]]` (static `b@M`).
- Torch core width14, horizon6, fixed readout, task-channel input, no sync/
  aux module in any arm (plain ARC core, 196 params), Adam lr0.001, batch32,
  clip1.0, gate all3 outputs NMSE≤0.01 per task, CPU single thread per run
  (6 parallel workers).
- Protocol: Phase1 **3,000 updates**, evaluate TaskA; Phase2 **2,500
  updates**; total5,000 optimizer updates.
- Arms (5×3=15), per-update loss in each phase:
  - `SEQUENTIAL`: Phase1 A only; Phase2 B only.
  - `SEQUENTIAL_REPLAY`: Phase1 A only; Phase2 `0.5*B + 0.5*A` (one replay
    minibatch per update, as v8/v9).
  - `JOINT_BALANCED`: both phases `0.5*A + 0.5*B`.
  - `JOINT_A_WEIGHTED`: both phases `(2/3)*A + (1/3)*B`.
  - `JOINT_ALTERNATE`: 500-update blocks alternating A,B,A,... starting with A
    across the whole run (11 blocks: 6 A blocks=3,000 A updates, 5 B
    blocks=2,500 B updates).
  Per-task sample counts recorded (`task_updates`).
- Final diagnostics (validation512): neuron-ablation profiles A/B, overlap,
  top4 Jaccard, effective neurons, temporal paths, w_l1_mass, effective rank,
  and at final W on train data the **per-task gradient cosine
  cos(gA,gB)** and smallest principal angle between top-4 gradient
  subspaces.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: Phase1 A pass count/median, final A/B test pass counts, both-task pass count (max3), medians A/B/combined test means, median cosAB, median smallest principal angle, overlap, effective neurons/paths, params, CPU.
- For each arm vs `SEQUENTIAL`: `both_pass_superior` iff arm both-task pass count > SEQUENTIAL; `combined_lower` iff arm median combined test mean < SEQUENTIAL; `upper_bound_supported` iff both.
- `H06_JOINT_UPPER_BOUND_V1_SUPPORTED` iff `JOINT_BALANCED` upper_bound_supported; else `_NOT_SUPPORTED`. Secondary arms reported descriptively. `alignment_increased` iff median cosAB of `JOINT_BALANCED` > that of `SEQUENTIAL` (descriptive test of the alignment part of P1). No threshold changes after outcomes.

## Limits

Synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch ARC-style core width14 horizon6 196 params, 5,000 optimizer updates, 5 arms×3 fresh seeds, 6 parallel CPU workers; joint arms use both-task updates per optimizer step so per-task sample counts exceed sequential (recorded, not equalized); single-neuron ablation/boundary and one-point gradient diagnostics only; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; verifier replays full training trajectories; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06ju_freeze.py`, `src/h06ju_runner.py`,
`src/h06ju_archive_manifest.py`, `src/h06ju_verify.py`,
config `configs/h06_joint_upper_bound_v1.json`,
`experiments/h06_joint_upper_bound_v1/`,
`reports/H06_JOINT_UPPER_BOUND_V1.md`.
