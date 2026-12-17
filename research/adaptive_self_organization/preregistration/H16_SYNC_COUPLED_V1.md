# H16/R18 independent synchronization mechanism coupled to ARC recurrent computation v1 — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**21** (7 arms ×3 fresh seeds); prior cumulative ledger2,462 -> **2,483**
(no fixed cap).

## Scope (from user-shared 2026-12-18 document)

Study a **synchronization mechanism with its own internal state and learnable
parameters, separate from the ARC core**, that learns ARC temporal evolution /
frequency / spectral / phase relations and coordinates, stabilizes and assists
ARC computation through synchronization with the computational circuit. The
mechanism and the ARC circuit are treated as a **coupled dynamical system**,
not as spectrum regularization inside ARC. Test whether synchronization
improves information transfer between specialized circuits, functional
separation, computation order, retention of existing function, circuit reuse
and composite operations. Compare always-on, only-when-needed, and
train-only modes, plus controls for equal capacity (non-synchronous
auxiliary), phase destruction and synchronization cut. Synthetic bounded v1
only; no broad H16/R18/final-target claim.

## Frozen model (coupled system)

Shared ARC-style core (torch, frozen `phi` imported from
`src/h10_arc_jepa_v2_model.py`, file unchanged): width14 dense `W`, fixed
readout `(h[12]-h[13])/sqrt2` at recurrence steps2/4/6, horizon6, input
`x0=.5u, x1=.5v, x[2+task]=.5` (taskA channel0, taskB channel1), h starts at x,
`h <- phi(h W^T)` each step. W initialized orthogonal via
`np.random.default_rng(seed)` QR (as prior studies).

**Synchronization module (independent state and parameters, 130 params):**
phase vector θ∈R^4, `θ0` init phases, angular frequency `ω∈R^4`
(init linspace(.2,1,4)), coupling `κ∈R^4` (init.5), injection gain `α∈R^4`
(init1), step `dt` (init.5), injection gate (init.1), observation projection
`P_obs∈R^{4×14}` and injection projection `P_inj∈R^{14×4}` (xavier/0.1 init).
Per recurrent step: `obs=tanh(P_obs h)`; `θ ← θ + dt*(ω + κ⊙sin(obs−θ))`;
`h ← h + gate*((α⊙cosθ) P_inj^T)`. Phase state persists across the six
recurrence steps and across updates within a run (reset to θ0 per forward).

**Controls:**
- `AUX_SAME_CAPACITY`: non-synchronous feedforward auxiliary with **exactly the
  same 130 parameters** (`Linear(14,4)+bias`, tanh, `Linear(4,14)+bias`),
  injection `h ← h + aux(h)`; no independent state.
- `SYNC_PHASE_BROKEN`: identical sync module/parameters, but observation uses
  `h` with a fixed seed-derived permutation of the 14 coordinates, so phase
  coupling cannot track the true computation.
- `SYNC_CUT`: identical sync module, but injected term is detached and
  multiplied by0 (ARC receives no synchronization input; sync sees ARC).
- `BASELINE`: plain ARC core, no sync/aux.

**Modes (arms):** `SYNC_ALWAYS` (active Phase1+Phase2+eval), `SYNC_WHEN_NEEDED`
(inactive Phase1, active Phase2+eval; "only when needed" = after a new task
arrives), `SYNC_TRAIN_ONLY` (active Phase1+Phase2 training, disabled at final
eval).

## Frozen protocol

- Fresh data seed `2026129200`; model seeds `2026129201..9203`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Shared basis `b=[.5u²,.5v²,.5uv]`; fresh mixers
  TaskA `[[1.0,0.25,-0.1],[-0.2,0.9,0.3],[0.2,-0.15,1.0]]`,
  TaskB `[[0.85,0.2,0.4],[0.3,1.0,-0.2],[-0.1,0.25,0.95]]`; targets `b@M` at
  readout steps2/4/6.
- Sequential protocol: Phase1 TaskA **2,500 updates**, Phase2 TaskB
  **2,500 updates** (5,000 total), Adam lr0.001 on all trainable parameters
  (core W + sync/aux jointly), batch32, clip1.0, CPU single thread per run
  (6 parallel workers; per-run CPU timing). Gate all three outputs
  NMSE≤0.01 per task on validation/test.
- Final diagnostics (validation512, eval-mode configuration of the arm):
  per task A,B single-neuron state-ablation profiles over 12 hidden neurons at
  every step (mean NMSE change over 3 outputs), normalized positive profiles,
  `profile_overlap_A_vs_B`, `top4_jaccard_A_vs_B`, effective neurons per task,
  temporal-boundary knockout at b=1..5 (zero h after step b) per task with
  effective temporal paths, `w_l1_mass`, effective rank W.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: TaskA/B val/test pass counts (max3 each,6
  total), both-task pass count (max3), medians of A/B/combined test means, A
  retention probe ratio? no probe ratio; medians of overlap, top4 Jaccard,
  effective neurons A/B, effective temporal paths A/B, w_l1_mass, effective
  rank, params, CPU.
- For each sync/aux arm vs `BASELINE`: `retention_improved` iff median TaskA
  test mean < BASELINE median AND TaskA pass count ≥ BASELINE;
  `acquisition_preserved` iff median TaskB test mean ≤ BASELINE median AND
  TaskB pass count ≥ BASELINE; `composite_improved` iff both-task pass count
  ≥ BASELINE AND median combined test mean < BASELINE; `arm_supported` iff
  all three.
- `H16_SYNC_SPECIFIC_EFFECT_SUPPORTED` iff `SYNC_ALWAYS` arm_supported AND
  `AUX_SAME_CAPACITY`,`SYNC_PHASE_BROKEN`,`SYNC_CUT` all NOT supported.
- `H16_SYNC_COUPLING_V1_SUPPORTED` iff sync-specific effect supported; else
  `_NOT_SUPPORTED`. Per-arm verdicts `H16_{ARM}_SUPPORTED` /
  `H16_{ARM}_NOT_SUPPORTED`; mode comparison always vs when-needed vs
  train-only reported descriptively. No threshold changes after outcomes.

## Limits

Synthetic shared-basis two-task quadratic proxy, ARC-style torch core width14
horizon6, one sync oscillator (4 phases,130 params), one seed set, 5,000
sequential updates, 6 parallel CPU workers; single-neuron ablation and
boundary-knockout proxies only; no spectral decomposition proof, no full
circuit equivalence, no biological validation or build/transport/contention
economics; verifier replays full training trajectories from seeds; broad
H16/R18 and final targets remain NOT_VERIFIED.

## Theory sketch (falsifiable)

Coupled phase dynamics can lock to periodic components of the hidden-state
trajectory if the coupling gain exceeds a critical value
(`κ > κ_c ≈ dt^-1 * |d obs/d h|^-1 * damping`), giving a low-dimensional
clock that stabilizes temporal order; if phase locking is irrelevant or
harmful, `SYNC_ALWAYS` will not beat `BASELINE`, and if gains come only from
extra capacity, `AUX_SAME_CAPACITY` will match it; if gains require coherent
phase tracking, `SYNC_PHASE_BROKEN`/`SYNC_CUT` will lose them. These are
explicit predictions checked empirically, not established results.

## Artifacts

`src/h16_sync_model.py`, `src/h16sc_freeze.py`, `src/h16sc_runner.py`,
`src/h16sc_archive_manifest.py`, `src/h16sc_verify.py`,
config `configs/h16_sync_coupled_v1.json`,
`experiments/h16_sync_coupled_v1/`,
`reports/H16_SYNC_COUPLED_V1.md`.
