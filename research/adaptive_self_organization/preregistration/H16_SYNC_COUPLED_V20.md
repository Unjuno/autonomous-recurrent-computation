# H16/R18 synchronization mechanism v20: fixed random injection projection per rank with disclosed capacity gap — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**21** (7 arms ×3 fresh seeds); prior cumulative ledger2,818 -> **2,839**
(no fixed cap).

## Scope

v19 showed ranks4/8 (and the phase-broken rank8) improve combined error over
BASELINE while rank non-monotonicity holds. This v20 asks whether the
**learned injection projection `P_inj`** matters: at ranks {1,2,4,8} it
freezes `P_inj` at its random init (all other sync parameters learnable) and
compares with the full rank-4 oscillator, a rank-4 phase-broken control and
BASELINE. Active learnable sync-parameter counts are disclosed exactly: the
oscillator has `32k+2`; the fixed-injection control has `18k+2`
(P_inj's `14k` frozen), so this is a *partial* capacity control, and capacity
conclusions are stated only within that disclosure. Fresh data/seeds;
synthetic proxy only; no broad H16/R18/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026131500`; model seeds `2026131501..1503`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA order_easy `[0.5u,0.5v,0.25(u+v)]` at steps2/4/6; TaskB static mixer
  `[[0.95,0.15,-0.2],[-0.25,0.9,0.25],[0.2,-0.35,1.0]]`.
- Torch core width14, horizon6, fixed readout, task-channel input; new thin
  subclass `h16_sync_model_v20.CoupledSyncARCV20` over frozen
  `CoupledSyncARCV10`, adding a `freeze_p_inj()` method
  (`self.sync.P_inj.requires_grad_(False)`).
- Phase1 TaskA **2,500 updates** (modules inactive); Phase2 TaskB **2,500
  updates** (10 blocks ×250) with module arms active Phase2 and eval; Adam
  lr0.001, batch32, clip1.0, gate all3 outputs NMSE≤0.01 per task, CPU single
  thread per run (6 parallel workers).
- Arms (7×3=21): `BASELINE`; `OSCILLATOR_R4` (n_phase4);
  `FIXED_INJ_R1/R2/R4/R8` (n_phase 1/2/4/8, `P_inj` frozen);
  `PHASE_BROKEN_R4` (n_phase4, permuted observation). `ARM_MODULE` mapping
  plus construction asserts on n_phase, phase mode and `P_inj.requires_grad`.
- Records: final A/B val/test NMSE/pass/means, combined, both pass, n_phase,
  params, sync params, sync active params, phase diagnostics, ablation
  overlap/Jaccard, effective neurons/paths, w_l1_mass, rank, checkpoint, CPU.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B val/test pass counts, both pass, medians A/B/combined test means, phase order/target error, overlap, Jaccard, effective neurons/paths, params/sync params/active sync params, CPU.
- For each module arm vs `BASELINE`: retention (A median< and pass≥), acquisition (B median≤ and pass≥), composite (both-pass≥ and combined<); `arm_supported` iff all three; per-arm verdicts `H16V20_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`.
- `learned_p_inj_irrelevant` iff `OSCILLATOR_R4` and `FIXED_INJ_R4` have equal supported status AND fixed-inj rank4 median combined ≤ oscillator rank4 median combined.
- `fixed_inj_rank_monotone` iff FIXED_INJ combined medians are nonincreasing R1→R8.
- `H16_FIXED_PROJECTION_V1_SUPPORTED` iff any `FIXED_INJ_*` arm supported AND `learned_p_inj_irrelevant`; else `_NOT_SUPPORTED`. Report `H16_FIXED_INJ_LEARNED_PROJECTION_IRRELEVANT`/`_RELEVANT`, `H16_FIXED_INJ_RANK_MONOTONE`/`_NOT_MONOTONE`. No threshold changes after outcomes.

## Limits

Synthetic shared-basis order_easy/static two-task quadratic proxy, torch core
width14 horizon6, oscillator ranks1/2/4/8, fixed-injection controls with
`18k+2` active sync parameters vs oscillator `32k+2` (disclosed partial
capacity match), phase-broken control at rank4, 7 arms×3 fresh seeds, 5,000
sequential updates, 6 parallel CPU workers; single-neuron ablation/boundary and
phase proxies only; verifier replays full training trajectories and asserts
wiring; no spectral proof, full circuit equivalence, biological validation or
economic movement cost; broad H16/R18 and final targets remain NOT_VERIFIED.

## Artifacts

`src/h16_sync_model_v20.py`, `src/h16v20_freeze.py`,
`src/h16v20_runner.py`, `src/h16v20_archive_manifest.py`,
`src/h16v20_verify.py`, config `configs/h16_sync_coupled_v20.json`,
`experiments/h16_sync_coupled_v20/`,
`reports/H16_SYNC_COUPLED_V20.md`.
