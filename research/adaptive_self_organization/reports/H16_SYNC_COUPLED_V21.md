# H16/R18 sync mechanism v21 (readout-vs-state injection at matched capacity) — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H16_SYNC_COUPLED_V21.md`; experiment: `../experiments/h16_sync_coupled_v21/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H16_INJECTION_LOCATION_V1_SUPPORTED`** with **`H16_INJECTION_LOCATION_SPECIFIC`**. `READOUT_INJ_R4` (injection only into h[12],h[13]) was the only module arm meeting all criteria vs BASELINE (A 1.2838, B .00069269, combined .64226 vs 1.4138/.0016411/.70727); the exactly-capacity-matched `STATE_INJ_R4` (both 130 active rank-4 sync params) was not supported (A 1.7615, combined .88098), nor `PHASE_BROKEN_R4` (.87835) or `FIXED_INJ_R4` (.83966). Independent verifier PASS6/6 full replay max diff0; new attempts15; cumulative ledger2,854.

Fresh data seed2026131600, model seeds2026131601–1603. Two tasks (order_easy A, static B), modules active Phase2+eval only, torch core width14/horizon6; readout arm masks the injected vector to indices12,13. Construction asserts on n_phase, phase mode, injection location and P_inj freeze.15 runs all ok.

## Results (medians over3 seeds)

| Arm (sync params) | A pass | B pass | A mean | B mean | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|
| BASELINE (0) | 0/3 | 3/3 | 1.4138 | 0.0016411 | 0.70727 | 54.6 |
| STATE_INJ_R4 (130) | 0/3 | 3/3 | 1.7615 | 0.00065586 | 0.88098 | 71.2 |
| READOUT_INJ_R4 (130) | 0/3 | 3/3 | **1.2838** | 0.00069269 | **0.64226** | 70.0 |
| PHASE_BROKEN_R4 (130) | 0/3 | 3/3 | 1.7562 | 0.00064292 | 0.87835 | 71.2 |
| FIXED_INJ_R4 (130) | 0/3 | 3/3 | 1.6786 | 0.00094953 | 0.83966 | 64.5 |

- Criteria vs BASELINE: only READOUT supported (A and B medians lower, equal pass counts, combined lower). location_specific true (state unsupported, readout supported with lower combined) → overall SUPPORTED.
- **Interpretation:** at exactly matched active capacity the injection *location* matters: readout-pair injection is the first supported module in this series, while full-state injection (and its phase-broken/fixed controls) is not. Caveats: 3-seed medians, no readout-side controls, TaskA never passes. Hypothesis-generating narrow positive; toy proxy only; broad H16/R18/final targets NOT_VERIFIED.
- **Next hypotheses:** readout-side phase-broken and fixed controls; readout injection at larger ranks; readout injection on the three-task retention protocol; combine with replay.

## Verification and artifacts

- Independent verifier `src/h16v21_verify.py`: **PASS 6/6** (`experiments/h16_sync_coupled_v21/verification.json`):11 pre-run text hashes + dataset SHA256 `17ed235c0e817a36342d4f7b2b5a94a1fb0a4d197e33c2dc63760150b18d4dc4`; archive31 files/417,766 bytes full hashes;15-run grid all ok; full replay all15 matches state dicts/metrics/diagnostics max diff0; params, asserts, summary, criteria, verdicts and ledger(15 new,prior2839,cumulative2854) recomputed.
- Code: `src/h16_sync_model_v21.py`, `src/h16v21_freeze.py`, `src/h16v21_runner.py`, `src/h16v21_archive_manifest.py`, `src/h16v21_verify.py`, reused frozen `src/h16_sync_model.py`/`h16_sync_model_v10.py`/`h16_sync_model_v20.py`/`h10_arc_jepa_v2_model.py`; config `configs/h16_sync_coupled_v21.json`; prereg `preregistration/H16_SYNC_COUPLED_V21.md`; experiment `experiments/h16_sync_coupled_v21/`; external archive `~/ARC_Library/ARC_AOS_h16_sync_coupled_v21`.
- Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, torch core width14 horizon6, rank-4 oscillators at exactly equal active capacity (130) between the two locations, fixed-injection and phase-broken controls (state side only), 5 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron ablation/boundary and phase proxies only; verifier replays full training trajectories and asserts wiring; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
