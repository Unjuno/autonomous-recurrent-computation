# H16/R18 synchronization mechanism v5: easier periodic task with explicit target-phase (clock) locking — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**15** (5 arms ×3 fresh seeds); prior cumulative ledger2,552 -> **2,567**
(no fixed cap).

## Scope

v4 showed the periodic task itself was unlearned at width14/horizon6/5,000
updates, making retention comparisons uninformative, and that observation
locking (v3/v4) yields locking but no behavioral gain. This v5 fixes both
issues: (a) an **easier time-dependent periodic task** whose target is linear
in the inputs with time-varying coefficients,
`g_s(u,v)=0.5·u·cos(πs/6)+0.5·v·sin(πs/6)` at read steps s∈{2,4,6}, so the
baseline can plausibly learn it; (b) **target-phase locking** of the
oscillator to the ideal clock `φ_s=πs/6` (known at each step) instead of to
the observation, giving the sync an explicit time signal it could inject into
the computation. Fresh data/seeds; synthetic proxy only; no broad
H16/R18/final-target claim.

## Frozen model

Same coupled system as v1–v4 (frozen phi, torch core width14, fixed readout,
task-channel input, `SyncOscillator` θ∈R⁴ 130 params). New file
`src/h16_sync_model_v5.py` adds `forward_time_lock` whose penalty is
`mean_s (sin(φ_s−θ_s))²` with `φ_s=πs/6` measured after the phase update at
each step (differentiable, no new parameters), plus final diagnostics
`target_phase_error=mean_s |sin(φ_s−θ_s)|` and order parameter.

## Frozen protocol

- Fresh data seed `2026129700`; model seeds `2026129701..9703`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA `periodic_easy`: target column k at read step s_k=2/4/6 is
  `g_{s_k}(u,v)`. TaskB `static`: basis `b=[.5u²,.5v²,.5uv]`, mixer
  `[[0.95,-0.2,0.25],[0.2,1.0,0.15],[-0.25,0.3,0.9]]`, target column k is
  `(b@M)[:,k]`.
- Phase1 TaskA **2,500 updates**, Phase2 TaskB **2,500 updates**
  (10 blocks ×250), Adam lr0.001, batch32, clip1.0, gate all3 outputs
  NMSE≤0.01 per task, CPU single thread per run (6 parallel workers).
- Arms (5×3=15): `BASELINE`; `SYNC_ALWAYS` (sync both phases+eval);
  `SYNC_TARGET_LOCK` (sync both phases+eval plus
  `lambda_lock=0.1` times target-phase penalty in both phases);
  `AUX_SAME_CAPACITY` (aux MLP 130 params); `SYNC_PHASE_BROKEN` (permuted
  observation).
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
- `H16_SYNC_SPECIFIC_EFFECT_V5_SUPPORTED` iff `SYNC_TARGET_LOCK`
  arm_supported AND `AUX_SAME_CAPACITY` and `SYNC_PHASE_BROKEN` both NOT
  supported. `H16_SYNC_COUPLING_V5_SUPPORTED` iff sync-specific effect
  supported; else `_NOT_SUPPORTED`. Per-arm verdicts `H16V5_{ARM}_SUPPORTED`/
  `_NOT_SUPPORTED`. No threshold changes after outcomes.

## Limits

Synthetic shared-basis periodic-easy/static two-task proxy, torch core width14
horizon6, one 4-phase 130-param oscillator, one 130-param aux MLP, 5 arms×3
fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron
ablation, boundary knockout and phase proxies only; no spectral proof, full
circuit equivalence, biological validation or economic movement cost;
verifier replays full training trajectories; broad H16/R18 and final targets
remain NOT_VERIFIED.

## Artifacts

`src/h16_sync_model_v5.py`, `src/h16v5_freeze.py`, `src/h16v5_runner.py`,
`src/h16v5_archive_manifest.py`, `src/h16v5_verify.py`,
config `configs/h16_sync_coupled_v5.json`,
`experiments/h16_sync_coupled_v5/`,
`reports/H16_SYNC_COUPLED_V5.md`.
