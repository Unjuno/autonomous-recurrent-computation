# H16/R18 synchronization mechanism v18: capacity-matched injection-shape controls (frozen-phase oscillator and fixed-random phase) — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**15** (5 arms ×3 fresh seeds); prior cumulative ledger2,765 -> **2,780**
(no fixed cap).

## Scope

v10 showed the oscillator's small effects are matched by an equal-capacity
feedforward aux and are indistinguishable from a phase-broken control. This
v18 closes the remaining shape question: is any effect specific to the
**learned oscilatory phase dynamics coupled to h**, or does any **rank-4
time-varying injection** with the same injection form suffice? It compares the
full oscillator with two shape-matched controls that share the identical
injection `gate*(alpha*cos(theta_t)) P_inj^T` and the same **61 active
learnable parameters** (alpha4, gate1, P_inj 56): `FROZEN_PHASE_OSC` keeps the
h-driven phase dynamics but freezes omega/kappa/theta0/dt/P_obs at init;
`RANDOM_PHASE` replaces the phase sequence by a fixed random sequence. Plus
`PHASE_BROKEN` and `BASELINE`. Fresh data/seeds; synthetic proxy only; no
broad H16/R18/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026131200`; model seeds `2026131201..1203`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA order_easy `[0.5u,0.5v,0.25(u+v)]` at steps2/4/6; TaskB static mixer
  `[[0.9,0.2,-0.15],[-0.25,0.95,0.3],[0.1,-0.3,1.0]]`.
- Torch core width14, horizon6, fixed readout, task-channel input; sync
  family from frozen `h16_sync_model.py`; new subclass file
  `h16_sync_model_v18.py` adds `RandomPhaseOscillator` (fixed uniform[-pi,pi]
  phase sequence per run from `seed+500000`, learnable alpha/gate/P_inj only,
  others requires_grad False) and a `CoupledSyncARCV18` variant selector;
  `FROZEN_PHASE_OSC` uses the standard oscillator with omega/kappa/theta0/dt/
  P_obs requires_grad False.
- Phase1 TaskA **2,500 updates** (modules inactive); Phase2 TaskB **2,500
  updates** (10 blocks ×250) with module arms active Phase2 and eval;
  Adam lr0.001, batch32, clip1.0, gate all3 outputs NMSE≤0.01 per task,
  CPU single thread per run (6 parallel workers).
- Arms (5×3=15): `BASELINE`; `OSCILLATOR` (130 active); `FROZEN_PHASE_OSC`
  (61 active); `RANDOM_PHASE` (61 active); `PHASE_BROKEN` (130 active,
  permuted observation).
- Records include `sync_active_params` (requires_grad count), final A/B val/
  test NMSE/pass/means, combined, both pass, phase diagnostics, ablation
  overlap/Jaccard, effective neurons/paths, w_l1_mass, rank, checkpoint, CPU.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B val/test pass counts (max3 each,6), both
  pass (max3), medians A/B/combined test means, phase order/target error,
  overlap, Jaccard, effective neurons/paths, params/active sync params, CPU.
- For each module arm vs `BASELINE`: `retention_improved` iff median A <
  BASELINE A AND A pass≥; `acquisition_preserved` iff median B ≤ BASELINE B
  AND B pass≥; `composite_improved` iff both-pass≥ AND median combined <
  BASELINE; `arm_supported` iff all three.
- `oscillator_specific` iff `OSCILLATOR` arm_supported AND
  `FROZEN_PHASE_OSC` and `RANDOM_PHASE` both NOT supported.
- `any_rank4_injection` iff `FROZEN_PHASE_OSC` or `RANDOM_PHASE` supported.
- `H16_INJECTION_SHAPE_V1_SUPPORTED` iff oscillator_specific; else
  `_NOT_SUPPORTED`. Per-arm verdicts `H16V18_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`;
  descriptive `H16_INJECTION_ANY_RANK4_SUPPORTED`/`_NOT_SUPPORTED`. No
  threshold changes after outcomes.

## Limits

Synthetic shared-basis order_easy/static two-task quadratic proxy, torch core
width14 horizon6, oscillator variants with 130 or 61 active sync parameters,
5 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers;
single-neuron ablation/boundary and phase proxies only; verifier replays full
training trajectories and asserts module wiring; no spectral proof, full
circuit equivalence, biological validation or economic movement cost; broad
H16/R18 and final targets remain NOT_VERIFIED.

## Artifacts

`src/h16_sync_model_v18.py`, `src/h16v18_freeze.py`,
`src/h16v18_runner.py`, `src/h16v18_archive_manifest.py`,
`src/h16v18_verify.py`, config `configs/h16_sync_coupled_v18.json`,
`experiments/h16_sync_coupled_v18/`,
`reports/H16_SYNC_COUPLED_V18.md`.
