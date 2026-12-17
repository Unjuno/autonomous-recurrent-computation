# H16/R18 synchronization mechanism v2: wider phase bank, three-task cumulative retention and phase-locking diagnostics — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**15** (5 arms ×3 fresh seeds); prior cumulative ledger2,483 -> **2,498**
(no fixed cap).

## Scope

v1 `h16_sync_coupled_v1` found only `SYNC_WHEN_NEEDED` met all criteria vs
baseline (combined1.1260 vs1.2353) while always-on was worse, train-only
collapsed at inference, a same-capacity aux also improved TaskA retention,
and TaskA never passed gate in any arm. v1 did not measure whether phases
actually locked, used one phase-bank size, and only two tasks. This v2 on
fresh data/seeds tests: (a) **wider phase bank k=8 vs k=4** (sync expressivity),
(b) **three-task cumulative retention** A→B→C, (c) **measured phase-locking
diagnostics** (order parameter and coupling error) at final evaluation, and
(d) **capacity and phase-destruction controls at k=8**. Synthetic proxy only;
no broad H16/R18/final-target claim.

## Frozen model

Same coupled system as v1 (frozen `src/h10_arc_jepa_v2_model.py` phi, ARC-style
torch core width14, fixed readout at steps2/4/6, task-channel input):
`obs=tanh(P_obs h)`, `θ←θ+dt(ω+κ⊙sin(obs−θ))`, `h←h+gate·(α⊙cosθ)P_injᵀ`,
phase state persisting across the six recurrence steps. `SyncOscillator` from
frozen v1 model file is reused with `n_phase` configurable; new file
`src/h16_sync_model_v2.py` adds only diagnostics `forward_diag` (order
parameter `mean_t |mean_k exp(iθ_k)|` and coupling error
`mean_t,k |sin(obs_k−θ_k)|`).

- Phase-bank parameter counts: k4 =130; k8 =258 (ω8,κ8,α8,θ0 8,dt1,gate1,
  P_obs8×14=112, P_inj14×8=112). Auxiliary control `AUX_SAME_CAPACITY_H9` =
  MLP 14→9→14 with biases =275 parameters (≥258, disclosed; conservative
  for capacity).
- Phase-broken k8: observation via fixed seed-derived coordinate permutation.

## Frozen protocol

- Fresh data seed `2026129300`; model seeds `2026129301..9303`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Shared basis `b=[.5u²,.5v²,.5uv]`; fresh mixers
  TaskA `[[0.95,0.3,0.15],[-0.25,1.0,0.2],[0.1,-0.3,0.9]]`,
  TaskB `[[0.9,-0.2,0.35],[0.3,0.85,0.25],[-0.15,0.2,1.0]]`,
  TaskC `[[1.0,0.2,-0.25],[-0.3,0.9,0.4],[0.25,-0.2,0.95]]`; targets `b@M` at
  readout steps2/4/6.
- Sequential protocol: Phase1 TaskA **2,000 updates**, Phase2 TaskB
  **2,000 updates**, Phase3 TaskC **2,000 updates** (6,000 total), Adam
  lr0.001 over core+sync/aux parameters, batch32, clip1.0, CPU single thread
  per run (6 parallel workers; per-run CPU timing).
- Arms (5×3=15): `BASELINE` (no sync); `SYNC_WHEN_NEEDED_K4` (sync inactive
  Phase1, active Phase2/3 and final eval; n_phase4); `SYNC_WHEN_NEEDED_K8`
  (same, n_phase8); `AUX_SAME_CAPACITY_H9` (aux active all phases and eval);
  `SYNC_PHASE_BROKEN_K8` (sync active all phases and eval with permuted
  observation, n_phase8).
- Final metrics validation/test for A,B,C (gate all three outputs NMSE≤0.01
  per task); diagnostics: neuron-ablation profiles for A,B,C (12 neurons),
  pairwise overlaps A-B, A-C, B-C, top4 Jaccards, effective neurons per task,
  temporal-boundary knockout effective paths per task, w_l1_mass, effective
  rank; for sync arms phase order parameter and coupling error at final eval.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B/C val/test pass counts (max3 each,9
  total), all-three pass count (max3), medians of A/B/C/combined (mean3) test
  means, overlaps/Jaccards, effective neurons/paths, phase diagnostics,
  params, CPU.
- For each non-baseline arm vs `BASELINE`:
  `old_tasks_retained` iff median A test mean < BASELINE A AND median B test
  mean < BASELINE B AND A pass count ≥ BASELINE A AND B pass count ≥
  BASELINE B; `acquisition_preserved` iff median C test mean ≤ BASELINE C AND
  C pass count ≥ BASELINE C; `composite_improved` iff all-three pass count ≥
  BASELINE AND median combined test mean < BASELINE; `arm_supported` iff all
  three.
- `H16_SYNC_SPECIFIC_EFFECT_V2_SUPPORTED` iff `SYNC_WHEN_NEEDED_K8` supported
  AND `AUX_SAME_CAPACITY_H9` and `SYNC_PHASE_BROKEN_K8` both NOT supported.
- `H16_SYNC_COUPLING_V2_SUPPORTED` iff sync-specific effect supported; else
  `_NOT_SUPPORTED`. Per-arm verdicts `H16V2_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`.
  k8 vs k4 comparison reported descriptively (combined medians). No threshold
  changes after outcomes.

## Limits

Synthetic shared-basis three-task quadratic proxy, ARC-style torch core
width14 horizon6, one oscillator with k4 or k8 phases (130/258 params),
aux275 params, 5 arms×3 fresh seeds, 6,000 sequential updates, 6 parallel CPU
workers; single-neuron ablation, boundary knockout and phase order/coupling
proxies only; no spectral proof, full circuit equivalence, biological
validation or economic movement cost; verifier replays full training
trajectories; broad H16/R18 and final targets remain NOT_VERIFIED.

## Artifacts

`src/h16_sync_model_v2.py`, `src/h16v2_freeze.py`, `src/h16v2_runner.py`,
`src/h16v2_archive_manifest.py`, `src/h16v2_verify.py`,
config `configs/h16_sync_coupled_v2.json`,
`experiments/h16_sync_coupled_v2/`,
`reports/H16_SYNC_COUPLED_V2.md`.
