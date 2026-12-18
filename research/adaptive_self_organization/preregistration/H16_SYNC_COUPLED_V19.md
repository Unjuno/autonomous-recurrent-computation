# H16/R18 synchronization mechanism v19: injection rank sweep {1,2,4,8} with a shape-matched phase-broken control — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**18** (6 arms ×3 fresh seeds); prior cumulative ledger2,780 -> **2,798**
(no fixed cap).

## Scope

v18 found that rank-4 injection variants (full oscillator, frozen phase,
random phase) and a phase-broken control are nearly indistinguishable and all
fail to beat the baseline. This v19 sweeps the **injection rank**
`n_phase ∈ {1,2,4,8}` (injection rank = n_phase; sync parameter counts
32k+2 = 34/66/130/258) with a shape-matched phase-broken control at rank 8, to
test whether any rank yields a supported gain and whether benefit increases
monotonically with rank. Fresh data/seeds; synthetic proxy only; no broad
H16/R18/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026131300`; model seeds `2026131301..1303`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA order_easy `[0.5u,0.5v,0.25(u+v)]` at steps2/4/6; TaskB static mixer
  `[[0.9,0.25,-0.1],[-0.2,0.95,0.2],[0.15,-0.3,1.05]]`.
- Torch core width14, horizon6, fixed readout, task-channel input; sync family
  from frozen files (`CoupledSyncARCV10` with coupling "oscillator" and
  per-arm `n_phase`); phase-broken via permuted observation.
- Phase1 TaskA **2,500 updates** (modules inactive); Phase2 TaskB **2,500
  updates** (10 blocks ×250) with module arms active Phase2 and eval; Adam
  lr0.001, batch32, clip1.0, gate all3 outputs NMSE≤0.01 per task, CPU single
  thread per run (6 parallel workers).
- Arms (6×3=18): `BASELINE`; `SYNC_R1`,`SYNC_R2`,`SYNC_R4`,`SYNC_R8`
  (n_phase1/2/4/8); `SYNC_BROKEN_R8` (n_phase8, permuted observation).
  `ARM_MODULE` mapping plus construction asserts on `n_phase` and module type.
- Records: final A/B val/test NMSE/pass/means, combined, both pass, n_phase,
  params, sync params, phase diagnostics, ablation overlap/Jaccard, effective
  neurons/paths, w_l1_mass, rank, checkpoint, CPU.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B val/test pass counts (max3 each,6), both
  pass (max3), medians A/B/combined test means, phase order/target error,
  overlap, Jaccard, effective neurons/paths, params/sync params, CPU.
- For each module arm vs `BASELINE`: `retention_improved` iff median A <
  BASELINE A AND A pass≥; `acquisition_preserved` iff median B ≤ BASELINE B
  AND B pass≥; `composite_improved` iff both-pass≥ AND median combined <
  BASELINE; `arm_supported` iff all three.
- `rank_monotone_benefit` iff combined medians are nonincreasing from rank1 to
  rank8 (combined_R1 >= combined_R2 >= combined_R4 >= combined_R8).
- `any_rank_supported` iff any of SYNC_R1/R2/R4/R8 arm_supported.
- `H16_RANK_SWEEP_V1_SUPPORTED` iff any_rank_supported AND rank_monotone_benefit;
  else `_NOT_SUPPORTED`. Per-arm verdicts `H16V19_{ARM}_SUPPORTED`/
  `_NOT_SUPPORTED`; `H16_RANK_MONOTONE_BENEFIT`/`_NOT_MONOTONE` and
  `H16_RANK_ANY_SUPPORTED`/`_NONE_SUPPORTED` reported. No threshold changes
  after outcomes.

## Limits

Synthetic shared-basis order_easy/static two-task quadratic proxy, torch core
width14 horizon6, oscillator ranks 1/2/4/8 (34–258 sync parameters), phase-
broken control at rank8, 6 arms×3 fresh seeds, 5,000 sequential updates, 6
parallel CPU workers; single-neuron ablation/boundary and phase proxies only;
verifier replays full training trajectories and asserts wiring; no spectral
proof, full circuit equivalence, biological validation or economic movement
cost; broad H16/R18 and final targets remain NOT_VERIFIED.

## Artifacts

`src/h16v19_freeze.py`, `src/h16v19_runner.py`,
`src/h16v19_archive_manifest.py`, `src/h16v19_verify.py`,
config `configs/h16_sync_coupled_v19.json`,
`experiments/h16_sync_coupled_v19/`,
`reports/H16_SYNC_COUPLED_V19.md`.
