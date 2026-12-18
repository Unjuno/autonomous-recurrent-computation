# H16/R18 synchronization mechanism v21: readout-vs-state injection location at exactly matched active capacity — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**15** (5 arms ×3 fresh seeds); prior cumulative ledger2,839 -> **2,854**
(no fixed cap).

## Scope

Exact active-capacity matching across injection *ranks* with a meaningful
oscillator requires arbitrary parameter freezing, so this v21 instead matches
active learnable capacity exactly (both rank-4 oscillators, 130 active sync
parameters) between two injection *locations*: every state step
(`STATE_INJ_R4`) vs only the readout pair `h[12],h[13]` (`READOUT_INJ_R4`).
Fixed random `P_inj` and phase-broken controls plus BASELINE complete a
5-arm set. Fresh data/seeds; synthetic proxy only; no broad H16/R18/
final-target claim.

## Frozen model and protocol

- Fresh data seed `2026131600`; model seeds `2026131601..1603`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA order_easy `[0.5u,0.5v,0.25(u+v)]` at steps2/4/6; TaskB static mixer
  `[[0.9,0.15,-0.3],[-0.2,1.0,0.25],[0.25,-0.2,0.9]]`.
- Torch core width14, horizon6, fixed readout, task-channel input; new thin
  subclass `h16_sync_model_v21.CoupledSyncARCV21` over frozen
  `CoupledSyncARCV20` adds `injection_location`: "state" (h ← h+inj) or
  "readout" (h ← h + inj⊙mask with mask1 only at indices12,13).
- Phase1 TaskA **2,500 updates** (modules inactive); Phase2 TaskB **2,500
  updates** (10 blocks ×250) with module arms active Phase2 and eval; Adam
  lr0.001, batch32, clip1.0, gate all3 outputs NMSE≤0.01 per task, CPU single
  thread per run (6 parallel workers).
- Arms (5×3=15): `BASELINE`; `STATE_INJ_R4`; `READOUT_INJ_R4`; `PHASE_BROKEN_R4`
  (state injection, permuted observation); `FIXED_INJ_R4` (state injection,
  `P_inj` frozen). All module arms use n_phase4 and thus have 130 total sync
  parameters (130 active except FIXED_INJ_R4 with 116 active). `ARM_MODULE`
  mapping plus construction asserts on n_phase, phase mode, injection
  location and `P_inj.requires_grad`.
- Records: final A/B val/test NMSE/pass/means, combined, both pass, n_phase,
  params, sync params, sync active params, injection location, phase
  diagnostics, ablation overlap/Jaccard, effective neurons/paths, w_l1_mass,
  rank, checkpoint, CPU.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B val/test pass counts, both pass, medians A/B/combined test means, phase order/target error, overlap, Jaccard, effective neurons/paths, params/sync params/active sync params, CPU.
- For each module arm vs `BASELINE`: retention (A median< and pass≥), acquisition (B median≤ and pass≥), composite (both-pass≥ and combined<); `arm_supported` iff all three; per-arm verdicts `H16V21_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`.
- `location_specific` iff exactly one of `STATE_INJ_R4`,`READOUT_INJ_R4` is supported AND that arm's median combined is strictly lower than the other's → `H16_INJECTION_LOCATION_SPECIFIC`; else `H16_INJECTION_LOCATION_NOT_SPECIFIC`.
- `H16_INJECTION_LOCATION_V1_SUPPORTED` iff location_specific; else `_NOT_SUPPORTED`. No threshold changes after outcomes.

## Limits

Synthetic shared-basis order_easy/static two-task quadratic proxy, torch core
width14 horizon6, rank-4 oscillators at exactly equal active capacity (130)
between the two locations, fixed-injection and phase-broken controls,
5 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers;
single-neuron ablation/boundary and phase proxies only; verifier replays full
training trajectories and asserts wiring; no spectral proof, full circuit
equivalence, biological validation or economic movement cost; broad H16/R18
and final targets remain NOT_VERIFIED.

## Artifacts

`src/h16_sync_model_v21.py`, `src/h16v21_freeze.py`,
`src/h16v21_runner.py`, `src/h16v21_archive_manifest.py`,
`src/h16v21_verify.py`, config `configs/h16_sync_coupled_v21.json`,
`experiments/h16_sync_coupled_v21/`,
`reports/H16_SYNC_COUPLED_V21.md`.
