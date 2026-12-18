# H16/R18 synchronization mechanism v22: readout-side control study (phase-broken, fixed projection, larger rank) — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**18** (6 arms ×3 fresh seeds); prior cumulative ledger2,854 -> **2,872**
(no fixed cap).

## Scope

v21 found readout-pair injection (h[12],h[13] only) was the first supported
module in the sync series at exactly matched capacity, but without readout-side
phase-broken or fixed-projection controls, and with 3-seed medians. This v22
reruns readout injection on fresh data/seeds with those controls and a larger
readout rank: `READOUT_R4` (reference), `READOUT_R4_BROKEN` (permuted
observation), `READOUT_R4_FIXED` (`P_inj` frozen), `READOUT_R8`, its
phase-broken counterpart, and `BASELINE`. Synthetic proxy only; no broad
H16/R18/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026131700`; model seeds `2026131701..1703`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA order_easy `[0.5u,0.5v,0.25(u+v)]` at steps2/4/6; TaskB static mixer
  `[[0.85,0.25,-0.15],[-0.3,1.0,0.2],[0.1,-0.2,0.95]]`.
- Same coupled model family as v21 (`CoupledSyncARCV21`, readout injection
  masks the injected vector to indices12,13); readout arms use rank4 or rank8.
  Phase1 TaskA **2,500 updates** (modules inactive); Phase2 TaskB **2,500
  updates** (10 blocks ×250) with module arms active Phase2 and eval; Adam
  lr0.001, batch32, clip1.0, gate all3 outputs NMSE≤0.01 per task, CPU single
  thread per run (6 parallel workers).
- Arms (6×3=18): `BASELINE`; `READOUT_R4`; `READOUT_R4_BROKEN`; `READOUT_R4_FIXED`;
  `READOUT_R8`; `READOUT_R8_BROKEN`. `ARM_SPEC` mapping plus construction
  asserts on n_phase, phase mode, injection location and `P_inj.requires_grad`.
- Records: final A/B val/test NMSE/pass/means, combined, both pass, n_phase,
  params, sync params, sync active params, injection location, phase
  diagnostics, ablation overlap/Jaccard, effective neurons/paths, w_l1_mass,
  rank, checkpoint, CPU.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B val/test pass counts, both pass, medians A/B/combined test means, phase order/target error, overlap, Jaccard, effective neurons/paths, params/sync params/active sync params, CPU.
- For each module arm vs `BASELINE`: retention (A median< and pass≥), acquisition (B median≤ and pass≥), composite (both-pass≥ and combined<); `arm_supported` iff all three; per-arm verdicts `H16V22_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`.
- `readout_specific` iff `READOUT_R4` supported AND `READOUT_R4_BROKEN` and `READOUT_R4_FIXED` both NOT supported → `H16_READOUT_SPECIFIC`; else `H16_READOUT_NOT_SPECIFIC`.
- `readout_rank_effect` iff `READOUT_R8` supported AND its median combined < `READOUT_R4` median → `H16_READOUT_RANK_EFFECT`; else `H16_READOUT_NO_RANK_EFFECT`.
- `H16_READOUT_INJECTION_V1_SUPPORTED` iff readout_specific; else `_NOT_SUPPORTED`. No threshold changes after outcomes.

## Limits

Synthetic shared-basis order_easy/static two-task quadratic proxy, torch core
width14 horizon6, readout-pair injection at rank4/8 with phase-broken and
fixed-projection controls, 6 arms×3 fresh seeds, 5,000 sequential updates, 6
parallel CPU workers; single-neuron ablation/boundary and phase proxies only;
verifier replays full training trajectories and asserts wiring; no spectral
proof, full circuit equivalence, biological validation or economic movement
cost; broad H16/R18 and final targets remain NOT_VERIFIED.

## Artifacts

`src/h16v22_freeze.py`, `src/h16v22_runner.py`,
`src/h16v22_archive_manifest.py`, `src/h16v22_verify.py`,
config `configs/h16_sync_coupled_v22.json`,
`experiments/h16_sync_coupled_v22/`,
`reports/H16_SYNC_COUPLED_V22.md`.
