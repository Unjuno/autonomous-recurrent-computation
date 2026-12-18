# H16/R18 synchronization mechanism v6: learnable order-easy time-dependent task with target-phase locking — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**15** (5 arms ×3 fresh seeds); prior cumulative ledger2,567 -> **2,582**
(no fixed cap).

## Scope

v4/v5 time-dependent tasks were not learned by any arm at width14/horizon6/
5,000 updates, making retention comparisons uninformative. This v6 uses an
**order-easy** time-dependent task that requires different functions at
different read steps but each function is trivially simple:
at s=2 predict `0.5u`, at s=4 predict `0.5v`, at s=6 predict `0.25(u+v)`.
This tests computation order with a target the baseline should be able to
learn, so sync/target-lock comparisons become meaningful. Fresh data/seeds;
synthetic proxy only; no broad H16/R18/final-target claim.

## Frozen model

Same coupled system as v5 (frozen phi, torch core width14, fixed readout,
task-channel input, `SyncOscillator` θ∈R⁴ 130 params, `CoupledSyncARCV5`
`forward_time_lock` with ideal-clock penalty `mean_s(sin(πs/6−θ_s))²` from
frozen v5 model file).

## Frozen protocol

- Fresh data seed `2026129800`; model seeds `2026129801..9803`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  - TaskA `order_easy`: target columns at read steps2/4/6 are
    `[0.5u, 0.5v, 0.25(u+v)]`.
  - TaskB `static`: basis `b=[.5u²,.5v²,.5uv]`, mixer
    `[[0.9,0.25,-0.2],[-0.3,1.0,0.2],[0.15,-0.25,0.95]]`, target column k is
    `(b@M)[:,k]`.
- Phase1 TaskA **2,500 updates**, Phase2 TaskB **2,500 updates**
  (10 blocks ×250), Adam lr0.001, batch32, clip1.0, gate all3 outputs NMSE≤0.01
  per task, CPU single thread per run (6 parallel workers).
- Arms (5×3=15): `BASELINE`; `SYNC_ALWAYS` (sync both phases+eval);
  `SYNC_TARGET_LOCK` (sync both phases+eval plus `lambda_lock=0.1` times
  target-phase penalty in both phases); `AUX_SAME_CAPACITY` (aux MLP
  130 params); `SYNC_PHASE_BROKEN` (permuted observation).
- Diagnostics (validation512, eval config): neuron profiles A/B, overlap,
  top4 Jaccard, effective neurons, temporal paths, phase order, target phase
  error for sync arms, w_l1_mass, effective rank.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B val/test pass counts (max3 each,6), both
  pass (max3), medians A/B/combined test means, overlap, Jaccard, effective
  neurons/paths, phase diagnostics, params, CPU.
- For each non-baseline arm vs `BASELINE`: `retention_improved` iff median A <
  BASELINE A AND A pass count ≥; `acquisition_preserved` iff median B ≤
  BASELINE B AND B pass count ≥; `composite_improved` iff both-pass count ≥
  BASELINE AND median combined < BASELINE; `arm_supported` iff all three.
- `H16_SYNC_SPECIFIC_EFFECT_V6_SUPPORTED` iff `SYNC_TARGET_LOCK`
  arm_supported AND `AUX_SAME_CAPACITY` and `SYNC_PHASE_BROKEN` both NOT
  supported. `H16_SYNC_COUPLING_V6_SUPPORTED` iff sync-specific effect
  supported; else `_NOT_SUPPORTED`. Per-arm verdicts `H16V6_{ARM}_SUPPORTED`/
  `_NOT_SUPPORTED`. No threshold changes after outcomes.

## Limits

Synthetic shared-basis order-easy/static two-task proxy, torch core width14
horizon6, one 4-phase 130-param oscillator, one 130-param aux MLP, 5 arms×3
fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron
ablation, boundary knockout and phase proxies only; no spectral proof, full
circuit equivalence, biological validation or economic movement cost;
verifier replays full training trajectories; broad H16/R18 and final targets
remain NOT_VERIFIED.

## Artifacts

`src/h16v6_freeze.py`, `src/h16v6_runner.py`,
`src/h16v6_archive_manifest.py`, `src/h16v6_verify.py`,
config `configs/h16_sync_coupled_v6.json`,
`experiments/h16_sync_coupled_v6/`,
`reports/H16_SYNC_COUPLED_V6.md`.
