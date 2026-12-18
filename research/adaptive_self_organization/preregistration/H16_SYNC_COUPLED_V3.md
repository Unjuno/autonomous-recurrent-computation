# H16/R18 synchronization mechanism v3: explicit phase-locking loss and event-triggered engagement — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**18** (6 arms ×3 fresh seeds); prior cumulative ledger2,516 -> **2,534**
(no fixed cap).

## Scope

v1 `h16_sync_coupled_v1` found only fixed `SYNC_WHEN_NEEDED` supported vs
baseline in a two-task protocol; v2 `h16_sync_coupled_v2` on three tasks was
overall NOT_SUPPORTED, with high internal phase order but no real-vs-broken
locking discrimination (locking error ~.60 everywhere). This v3 tests my
recorded next hypotheses on fresh data/seeds: (a) an **explicit
phase-locking loss** `lambda_lock * mean_t,s (sin(obs_s−θ_s))²` (`lambda_lock
=0.1`) that directly penalizes mismatch between observed hidden-state phase
`obs=tanh(P_obs h)` and oscillator phase θ (no new parameters), and (b) an
**event-triggered engagement** mode where sync is active only in blocks whose
probe objective rose above `1.05×` the best-so-far value (deterministic,
block-wise). Two-task protocol retained for comparability with v1. Synthetic
proxy only; no broad H16/R18/final-target claim.

## Frozen model

Same coupled system as v1/v2 (frozen `src/h10_arc_jepa_v2_model.py` phi,
ARC-style torch core width14, fixed readout at steps2/4/6, task-channel input,
`SyncOscillator` from frozen v1 file reused unchanged: θ∈R⁴, `obs=tanh(P_obs
h)`, `θ←θ+dt(ω+κ⊙sin(obs−θ))`, `h←h+gate·(α⊙cosθ)P_injᵀ`, 130 params). New
file `src/h16_sync_model_v3.py` adds `forward_lock` (same forward but returns
the mean over steps of `(sin(obs−θ))²` as a differentiable penalty before the
phase update) and reuses `AuxSameCapacity` (130 params) as capacity control.

## Frozen protocol

- Fresh data seed `2026129500`; model seeds `2026129501..9503`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Shared basis `b=[.5u²,.5v²,.5uv]`; fresh mixers
  TaskA `[[1.0,-0.2,0.3],[0.2,0.9,-0.25],[-0.15,0.35,1.0]]`,
  TaskB `[[0.95,0.15,-0.3],[0.25,1.0,0.2],[-0.2,-0.25,0.9]]`; targets `b@M`
  at readout steps2/4/6.
- Sequential Phase1 TaskA **2,500 updates**, Phase2 TaskB **2,500 updates**
  (10 blocks ×250 in Phase2), Adam lr0.001 joint over core+sync/aux, batch32,
  clip1.0, gate all three outputs NMSE≤0.01 per task, CPU single thread per run
  (6 parallel workers).
- Arms (6×3=18):
  - `BASELINE` no sync/aux.
  - `SYNC_WHEN_NEEDED_K4`: sync active Phase2+eval (v1 mode).
  - `SYNC_LOCK_LOSS` (primary): sync active Phase2+eval plus
    `lambda_lock=0.1` times lock penalty in the Phase2 training loss.
  - `SYNC_EVENT_TRIGGERED`: sync active in Phase2 block b iff b==0 or
    `J_b > 1.05*best_J` where `J_b` is the probe combined objective at block
    start (`0.5*(qA+qB)`) and best_J is the running minimum since Phase2
    start (updated at each block start); final evaluation uses sync iff the
    last block decision was active (decision history recorded).
  - `AUX_SAME_CAPACITY`: aux MLP active all phases/eval (130 params control).
  - `SYNC_PHASE_BROKEN`: sync active all phases/eval with fixed permuted
    observation (130 params control).
- Diagnostics (validation512, eval-mode config of the arm): neuron-ablation
  profiles A/B, profile overlap, top4 Jaccard, effective neurons, temporal
  boundary paths, phase order parameter and locking error, w_l1_mass,
  effective rank.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B val/test pass counts (max3 each,6 total),
  both-task pass count (max3), medians of A/B/combined test means, overlap,
  top4 Jaccard, effective neurons/paths, phase diagnostics, params, CPU.
- For each sync/aux arm vs `BASELINE`: `retention_improved` iff median A <
  BASELINE A AND A pass count ≥ BASELINE; `acquisition_preserved` iff median B
  ≤ BASELINE B AND B pass count ≥ BASELINE; `composite_improved` iff
  both-task pass count ≥ BASELINE AND median combined test mean < BASELINE;
  `arm_supported` iff all three.
- Primary specificity: `H16_SYNC_SPECIFIC_EFFECT_V3_SUPPORTED` iff
  `SYNC_LOCK_LOSS` arm_supported AND `AUX_SAME_CAPACITY` and
  `SYNC_PHASE_BROKEN` both NOT supported.
- `H16_SYNC_COUPLING_V3_SUPPORTED` iff sync-specific effect supported; else
  `_NOT_SUPPORTED`. Per-arm verdicts `H16V3_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`;
  event-triggered/k4 comparisons and phase diagnostics reported
  descriptively. No threshold changes after outcomes.

## Limits

Synthetic shared-basis two-task quadratic proxy, ARC-style torch core width14
horizon6, one 4-phase 130-param oscillator, one 130-param aux MLP, 6 arms×3
fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron
ablation, boundary knockout and phase order/coupling proxies only; no spectral
proof, full circuit equivalence, biological validation or economic movement
cost; verifier replays full training trajectories; broad H16/R18 and final
targets remain NOT_VERIFIED.

## Artifacts

`src/h16_sync_model_v3.py`, `src/h16v3_freeze.py`, `src/h16v3_runner.py`,
`src/h16v3_archive_manifest.py`, `src/h16v3_verify.py`,
config `configs/h16_sync_coupled_v3.json`,
`experiments/h16_sync_coupled_v3/`,
`reports/H16_SYNC_COUPLED_V3.md`.
