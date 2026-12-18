# H16/R18 synchronization mechanism v4 on a genuinely periodic temporal task — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**18** (6 arms ×3 fresh seeds); prior cumulative ledger2,534 -> **2,552**
(no fixed cap).

## Scope

v1–v3 used static inputs where the target did not require an internal clock;
v3 showed the lock loss achieves real phase locking but without behavioral
benefit. This v4 tests the recorded next hypothesis on a **genuinely periodic
temporal task**: the scalar read at each read step s∈{2,4,6} is
`g_s(u,v)=0.5·sin(πs/3+πu)·cos(πs/6+πv)`, so correct outputs require a
time-dependent internal representation. A synchronization oscillator advances
its own phase every recurrence step and could supply an explicit clock. Fresh
data/seeds; synthetic proxy only; no broad H16/R18/final-target claim.

## Frozen model

Same coupled system as v1/v3 (frozen `src/h10_arc_jepa_v2_model.py` phi, torch
core width14 horizon6 fixed readout `(h12−h13)/√2` at steps2/4/6,
task-channel input; `SyncOscillator` from frozen v1 file, θ∈R⁴, 130 params;
`CoupledSyncARCV3.forward_lock` from frozen v3 file for the lock penalty).

## Frozen protocol

- Fresh data seed `2026129600`; model seeds `2026129601..9603`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  - TaskA `periodic`: target column k (read step s_k=2/4/6) is
    `g_{s_k}(u,v)`.
  - TaskB `static`: shared basis `b=[.5u²,.5v²,.5uv]`, mixer
    `[[0.9,0.2,-0.3],[-0.25,1.0,0.15],[0.3,-0.2,0.95]]`, target column k is
    `(b@M)[:,k]` at every read step.
  Targets normalized per task by train variance; gate all three outputs
  NMSE≤0.01 per task.
- Protocol: Phase1 TaskA **2,500 updates**, Phase2 TaskB **2,500 updates**
  (10 blocks ×250), Adam lr0.001 joint over core+sync/aux, batch32, clip1.0,
  CPU single thread per run (6 parallel workers).
- Arms (6×3=18): `BASELINE` (no sync/aux); `SYNC_ALWAYS` (sync both phases and
  eval); `SYNC_LOCK_LOSS` (sync both phases and eval plus
  `lambda_lock=0.1` lock penalty in both phases); `SYNC_WHEN_NEEDED` (sync
  Phase2 and eval); `AUX_SAME_CAPACITY` (aux MLP 130 params both phases and
  eval); `SYNC_PHASE_BROKEN` (sync both phases and eval with fixed permuted
  observation).
- Diagnostics (validation512, eval config): neuron-ablation profiles A/B,
  overlap, top4 Jaccard, effective neurons, temporal boundary paths, phase
  order parameter, locking error, w_l1_mass, effective rank.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B val/test pass counts (max3 each,6), both
  pass (max3), medians A/B/combined test means, overlap, Jaccard, effective
  neurons/paths, phase diagnostics, params, CPU.
- For each non-baseline arm vs `BASELINE`: `retention_improved` iff median A <
  BASELINE A AND A pass count ≥; `acquisition_preserved` iff median B ≤
  BASELINE B AND B pass count ≥; `composite_improved` iff both-pass count ≥
  BASELINE AND median combined < BASELINE; `arm_supported` iff all three.
- Primary specificity:
  `H16_SYNC_SPECIFIC_EFFECT_V4_SUPPORTED` iff at least one of
  `SYNC_ALWAYS`,`SYNC_LOCK_LOSS` is arm_supported AND both
  `AUX_SAME_CAPACITY` and `SYNC_PHASE_BROKEN` are NOT supported.
- `H16_SYNC_COUPLING_V4_SUPPORTED` iff sync-specific effect supported; else
  `_NOT_SUPPORTED`. Per-arm verdicts `H16V4_{ARM}_SUPPORTED`/
  `_NOT_SUPPORTED`. No threshold changes after outcomes.

## Limits

Synthetic shared-basis periodic/static two-task proxy, torch core width14
horizon6, one 4-phase 130-param oscillator, one 130-param aux MLP, 6 arms×3
fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron
ablation, boundary knockout and phase order/coupling proxies only; no
spectral proof, full circuit equivalence, biological validation or economic
movement cost; verifier replays full training trajectories; broad H16/R18 and
final targets remain NOT_VERIFIED.

## Artifacts

`src/h16v4_freeze.py`, `src/h16v4_runner.py`,
`src/h16v4_archive_manifest.py`, `src/h16v4_verify.py`,
config `configs/h16_sync_coupled_v4.json`,
`experiments/h16_sync_coupled_v4/`,
`reports/H16_SYNC_COUPLED_V4.md`.
