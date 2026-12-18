# H16/R18 synchronization mechanism v7: separating time-dependent task learnability from forgetting (post-Phase1 evaluation, longer Phase1) — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**15** (5 arms ×3 fresh seeds); prior cumulative ledger2,582 -> **2,597**
(no fixed cap).

## Scope

v4–v6 time-dependent tasks were all unlearned at final evaluation, but final A
was measured only after TaskB training, so learnability and forgetting were
confounded. This v7 uses the same order-easy time-dependent task with
**Phase1 extended to 3,000 updates** and, critically, **evaluates TaskA
immediately after Phase1** (before any TaskB training), recording
`phase1_A_test_pass_count` and mean. It then runs Phase2 TaskB 2,500 updates
and reports final A/B. This separates "core cannot learn the task" from
"core learns then forgets". Fresh data/seeds; synthetic proxy only; no broad
H16/R18/final-target claim.

## Frozen model

Same coupled system as v6 (frozen phi, torch core width14, fixed readout,
task-channel input, `SyncOscillator` θ∈R⁴ 130 params, `CoupledSyncARCV5`
target-clock penalty from frozen v5 model file).

## Frozen protocol

- Fresh data seed `2026129900`; model seeds `2026129901..9903`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA `order_easy`: target columns at read steps2/4/6 are
  `[0.5u, 0.5v, 0.25(u+v)]`. TaskB `static`: basis `b=[.5u²,.5v²,.5uv]`,
  mixer `[[0.9,0.25,-0.2],[-0.3,1.0,0.2],[0.15,-0.25,0.95]]`.
- Phase1 TaskA **3,000 updates**; immediately evaluate TaskA val/test with
  the Phase1 configuration of the arm (recorded as `phase1_A_*`).
  Phase2 TaskB **2,500 updates** (10 blocks ×250); evaluate final A/B.
  Adam lr0.001, batch32, clip1.0, gate all3 outputs NMSE≤0.01 per task,
  CPU single thread per run (6 parallel workers).
- Arms (5×3=15): `BASELINE`; `SYNC_ALWAYS`; `SYNC_TARGET_LOCK`
  (target-clock penalty0.1 both phases); `AUX_SAME_CAPACITY` (130-param MLP);
  `SYNC_PHASE_BROKEN` (permuted observation).
- Diagnostics (validation512, eval config): neuron profiles A/B, overlap,
  top4 Jaccard, effective neurons, temporal paths, phase order, target phase
  error, w_l1_mass, effective rank.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: `phase1_A_test_pass_count`, median
  `phase1_A_test_mean`, A/B final val/test pass counts (max3 each,6), both
  pass (max3), medians A/B/combined test means, forgetting factor
  `final_A_mean/phase1_A_mean`, overlap, Jaccard, effective neurons/paths,
  phase diagnostics, params, CPU.
- For each non-baseline arm vs `BASELINE`:
  `phase1_A_learned` iff arm `phase1_A_test_pass_count` == 3 AND BASELINE
  `phase1_A_test_pass_count` == 3 (task demonstrably learnable by the core);
  `retention_improved` iff final median A < BASELINE final A AND final A pass
  count ≥ BASELINE; `acquisition_preserved` iff final median B ≤ BASELINE B
  AND B pass count ≥; `composite_improved` iff both-pass count ≥ BASELINE AND
  median combined < BASELINE; `arm_supported` iff all four.
- `H16_SYNC_SPECIFIC_EFFECT_V7_SUPPORTED` iff `SYNC_TARGET_LOCK`
  arm_supported AND `AUX_SAME_CAPACITY` and `SYNC_PHASE_BROKEN` both NOT
  supported. `H16_SYNC_COUPLING_V7_SUPPORTED` iff sync-specific effect
  supported; else `_NOT_SUPPORTED`. Per-arm verdicts `H16V7_{ARM}_SUPPORTED`/
  `_NOT_SUPPORTED`. If BASELINE does not learn TaskA after 3,000 updates,
  all arms are `_NOT_SUPPORTED` and the result declares the time-dependent
  task family beyond the bounded core (next step: per-step clock input or a
  smaller target). No threshold changes after outcomes.

## Limits

Synthetic shared-basis order-easy/static two-task proxy, torch core width14
horizon6, one 4-phase 130-param oscillator, one 130-param aux MLP, 5 arms×3
fresh seeds, 5,500 sequential updates, 6 parallel CPU workers; single-neuron
ablation, boundary knockout and phase proxies only; no spectral proof, full
circuit equivalence, biological validation or economic movement cost;
verifier replays full training trajectories; broad H16/R18 and final targets
remain NOT_VERIFIED.

## Artifacts

`src/h16v7_freeze.py`, `src/h16v7_runner.py`,
`src/h16v7_archive_manifest.py`, `src/h16v7_verify.py`,
config `configs/h16_sync_coupled_v7.json`,
`experiments/h16_sync_coupled_v7/`,
`reports/H16_SYNC_COUPLED_V7.md`.
