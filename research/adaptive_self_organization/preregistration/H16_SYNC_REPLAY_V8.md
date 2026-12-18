# H16/R18 synchronization on top of experience replay v8: does sync add to the only retention-restoring mechanism? — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**18** (6 arms ×3 fresh seeds); prior cumulative ledger2,597 -> **2,615**
(no fixed cap).

## Scope

v7 established that the time-dependent task is learned after Phase1
(3/3 all arms) and then catastrophically forgotten after TaskB (0/3;
forgetting 22.6k–56.0k×), with no sync-specific effect; prior
`h06_rl_replay_scheduling_v1` showed data replay is the only mechanism in this
series that restored old-task gates. This v8 asks whether synchronization adds
anything **on top of replay**: with TaskA minibatches replayed throughout
Phase2, does a coupled phase oscillator further improve retention, acquisition
or composite performance versus replay alone, and do phase-broken/aux controls
match it? Fresh data/seeds; synthetic proxy only; no broad H16/R18/final-target
claim.

## Frozen model and protocol

- Fresh data seed `2026130000`; model seeds `2026130001..0003`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA `order_easy` targets `[0.5u, 0.5v, 0.25(u+v)]` at read steps2/4/6;
  TaskB `static` quadratic mixer
  `[[0.9,0.25,-0.2],[-0.3,1.0,0.2],[0.15,-0.25,0.95]]`.
- Torch core width14, horizon6, fixed readout, task-channel input;
  sync oscillator θ∈R⁴ 130 params; aux MLP 130 params; Adam lr0.001 joint,
  batch32, clip1.0, gate all3 outputs NMSE≤0.01 per task, CPU single thread
  per run (6 parallel workers).
- Phase1 TaskA **3,000 updates** (no sync/aux/replay), then evaluate TaskA.
  Phase2 TaskB **2,500 updates** (10 blocks ×250). In Phase2, all replay arms
  draw one TaskA minibatch per update and use
  `loss = 0.5*loss_current + 0.5*loss_A` where `loss_current` is the TaskB
  NMSE (plus target-lock penalty for the lock arm) computed with the arm's
  module flags and `loss_A` is plain TaskA NMSE under the same flags.
- Arms (6×3=18):
  - `BASELINE`: no replay, no sync/aux.
  - `REPLAY_ONLY`: replay in Phase2, no modules.
  - `SYNC_REPLAY`: replay + sync active Phase2 and eval.
  - `SYNC_TARGET_LOCK_REPLAY`: replay + sync active Phase2/eval + target-clock
    penalty0.1 in Phase2.
  - `AUX_REPLAY`: replay + aux MLP active Phase2/eval (capacity control).
  - `SYNC_BROKEN_REPLAY`: replay + sync active Phase2/eval with permuted
    observation (phase control).
- Diagnostics (validation512, eval config): neuron profiles A/B, overlap,
  top4 Jaccard, effective neurons, temporal paths, phase order, target phase
  error, w_l1_mass, effective rank.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: Phase1 A pass count/median mean, final A/B val/
  test pass counts (max3 each,6), both pass (max3), medians A/B/combined test
  means, forgetting factor, overlap, Jaccard, effective neurons/paths, phase
  diagnostics, params, CPU.
- Primary reference is `REPLAY_ONLY` (isolates sync's incremental effect).
  For each module arm (`SYNC_REPLAY`,`SYNC_TARGET_LOCK_REPLAY`,
  `AUX_REPLAY`,`SYNC_BROKEN_REPLAY`) vs `REPLAY_ONLY`:
  `phase1_A_learned` iff both arm and reference Phase1 A pass count==3;
  `retention_improved` iff final median A < reference AND A pass count ≥;
  `acquisition_preserved` iff final median B ≤ reference AND B pass count ≥;
  `composite_improved` iff both-pass count ≥ reference AND median combined <
  reference; `arm_supported` iff all four.
- `H16_SYNC_REPLAY_SPECIFIC_EFFECT_V8_SUPPORTED` iff `SYNC_REPLAY`
  arm_supported AND `AUX_REPLAY` and `SYNC_BROKEN_REPLAY` both NOT supported.
  `H16_SYNC_REPLAY_V8_SUPPORTED` iff sync-specific effect supported; else
  `_NOT_SUPPORTED`. Per-arm verdicts `H16V8_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`;
  replay-only is the reference. Descriptive comparison vs `BASELINE` also
  reported. No threshold changes after outcomes.

## Limits

Synthetic shared-basis order-easy/static two-task proxy, torch core width14
horizon6, one 4-phase 130-param oscillator, one 130-param aux MLP, fixed replay
count1 in Phase2, 6 arms×3 fresh seeds, 5,500 sequential updates, 6 parallel
CPU workers; single-neuron ablation, boundary knockout and phase proxies only;
no spectral proof, full circuit equivalence, biological validation or economic
movement cost; verifier replays full training trajectories; broad H16/R18 and
final targets remain NOT_VERIFIED.

## Artifacts

`src/h16v8_freeze.py`, `src/h16v8_runner.py`,
`src/h16v8_archive_manifest.py`, `src/h16v8_verify.py`,
config `configs/h16_sync_replay_v8.json`,
`experiments/h16_sync_replay_v8/`,
`reports/H16_SYNC_REPLAY_V8.md`.
