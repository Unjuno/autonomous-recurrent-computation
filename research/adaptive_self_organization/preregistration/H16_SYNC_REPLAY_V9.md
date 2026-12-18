# H16/R18 corrected-control sync+replay v9: genuinely wired aux and phase-broken arms with construction-time assertions — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**15** (5 arms ×3 fresh seeds); prior cumulative ledger2,615 -> **2,630**
(no fixed cap).

## Scope

v8 left specificity OPEN because arm-name renames left two v7 checks, so
`AUX_REPLAY` never received the auxiliary injection and `SYNC_BROKEN_REPLAY`
kept real phase observation (their metrics exactly equaled replay-only/sync).
This v9 reruns the same replay protocol on fresh data/seeds with **explicit
arm→module mapping and construction-time assertions** so the aux arm is a real
130-parameter non-synchronous auxiliary and the broken arm really permutes the
phase observation. It tests whether the v8 descriptive ranking (target-lock
best joint, sync intermediate, replay-only worst A/best B) survives with valid
controls, and whether the sync effect is specific. Synthetic proxy only; no
broad H16/R18/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026130100`; model seeds `2026130101..0103`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA `order_easy` targets `[0.5u, 0.5v, 0.25(u+v)]` at read steps2/4/6;
  TaskB `static` quadratic mixer
  `[[0.9,0.3,-0.25],[-0.35,1.0,0.2],[0.25,-0.15,0.9]]`.
- Torch core width14, horizon6, fixed readout, task-channel input; sync
  oscillator θ∈R⁴ 130 params; aux MLP 14→4→14 130 params; Adam lr0.001,
  batch32, clip1.0, gate all3 outputs NMSE≤0.01 per task, CPU single thread
  per run (6 parallel workers).
- Phase1 TaskA **3,000 updates** (plain), evaluate A. Phase2 TaskB
  **2,500 updates** (10 blocks ×250) with TaskA replay in every arm:
  `loss=0.5*loss_current+0.5*loss_A`.
- Arms (5×3=15) with explicit mapping:
  - `REPLAY_ONLY` none (reference).
  - `SYNC_REPLAY` sync active Phase2+eval.
  - `SYNC_TARGET_LOCK_REPLAY` sync active Phase2+eval plus target-clock
    penalty0.1 in Phase2.
  - `AUX_REPLAY_TRUE` aux active Phase2+eval (sync absent).
  - `SYNC_BROKEN_REPLAY_TRUE` sync active Phase2+eval with permuted
    observation.
- Construction-time assertions (in runner and verifier): aux arm has
  `model.aux is not None and model.sync is None`; sync/lock/broken arms have
  `model.sync is not None and model.aux is None` and broken arm
  `model.phase_mode=="broken"`; replay-only has neither.
- Diagnostics as v8 (profiles A/B, overlap, Jaccard, effective neurons,
  temporal paths, phase order, target error, w_l1_mass, effective rank).

## Frozen criteria and verdicts

- Summary per arm over3 seeds: Phase1 A pass count/median mean, final A/B val/
  test pass counts, both pass, medians A/B/combined test means, forgetting
  factor, overlaps, effective neurons/paths, phase diagnostics, params, CPU.
- Primary reference `REPLAY_ONLY`. For each module arm (`SYNC_REPLAY`,
  `SYNC_TARGET_LOCK_REPLAY`, `AUX_REPLAY_TRUE`, `SYNC_BROKEN_REPLAY_TRUE`):
  `phase1_A_learned` iff both arm and reference Phase1 A pass count==3;
  `retention_improved` iff final A median < reference AND A pass ≥;
  `acquisition_preserved` iff B median ≤ reference AND B pass ≥;
  `composite_improved` iff both-pass ≥ reference AND combined <;
  `arm_supported` iff all four.
- `H16_SYNC_REPLAY_SPECIFIC_EFFECT_V9_SUPPORTED` iff `SYNC_REPLAY`
  arm_supported AND `AUX_REPLAY_TRUE` and `SYNC_BROKEN_REPLAY_TRUE` both NOT
  supported. `H16_SYNC_REPLAY_V9_SUPPORTED` iff specific effect supported;
  else `_NOT_SUPPORTED`. Per-arm verdicts `H16V9_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`;
  target-lock arm compared descriptively. No threshold changes after outcomes.

## Limits

Synthetic shared-basis order-easy/static two-task proxy, torch core width14
horizon6, one 4-phase 130-param oscillator, one 130-param aux MLP, fixed
replay count1 in Phase2, 5 arms×3 fresh seeds, 5,500 sequential updates,
6 parallel CPU workers; single-neuron ablation, boundary knockout and phase
proxies only; no spectral proof, full circuit equivalence, biological
validation or economic movement cost; verifier replays full training
trajectories and re-asserts wiring; broad H16/R18 and final targets remain
NOT_VERIFIED.

## Artifacts

`src/h16v9_freeze.py`, `src/h16v9_runner.py`,
`src/h16v9_archive_manifest.py`, `src/h16v9_verify.py`,
config `configs/h16_sync_replay_v9.json`,
`experiments/h16_sync_replay_v9/`,
`reports/H16_SYNC_REPLAY_V9.md`.
