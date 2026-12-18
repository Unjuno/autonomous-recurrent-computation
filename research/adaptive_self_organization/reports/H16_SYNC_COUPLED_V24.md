# H16/R18 sync mechanism v24 (three-task state injection with controls and scalar readout) — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H16_SYNC_COUPLED_V24.md`; experiment: `../experiments/h16_sync_coupled_v24/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H16_STATE_INJECTION_V1_NOT_SUPPORTED`**; **`H16_STATE_NOT_SPECIFIC`** and **`H16_SCALAR_NOT_BETTER_THAN_STATE`**. The v23 STATE_R4 support did not replicate on fresh seeds: no module arm met the frozen criteria (old-task retention fails everywhere; TaskB medians 3.62–11.87 vs baseline 3.28), TaskA never passed, and the scalar-readout arm was not better than state injection. Independent verifier v3 PASS6/6 full replay max diff0; new attempts15; cumulative ledger2,902.

Fresh data seed2026131900, model seeds2026131901–1903. Three tasks A→B→C at 2,000 updates each, modules active Phase2+eval, rank4 (130 params). STATE arms plus SCALAR_READOUT_R4 (injection added only to the output scalar). `ARM_SPEC` with asserts.15 runs all ok.

## Results (medians over3 seeds)

| Arm (sync params) | A pass | B pass | C pass | A mean | B mean | C mean | All-3 | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE (0) | 0/3 | 0/3 | 2/3 | 4.5708 | **3.2756** | 0.0028529 | 0 | **2.6164** | 66.4 |
| STATE_R4 (130) | 0/3 | 0/3 | 3/3 | 4.2798 | 11.873 | 0.0015029 | 0 | 5.9983 | 92.4 |
| STATE_R4_BROKEN (130) | 0/3 | 0/3 | 3/3 | 3.2470 | 9.2872 | 0.0019167 | 0 | 5.0474 | 95.0 |
| STATE_R4_FIXED (130) | 0/3 | 0/3 | 3/3 | 5.7327 | 3.6238 | 0.0014348 | 0 | 2.7377 | 89.0 |
| SCALAR_READOUT_R4 (130) | 0/3 | 0/3 | 3/3 | 3.0643 | 5.5101 | 0.0014450 | 0 | 2.8585 | 84.3 |

- Criteria vs BASELINE: retention false for every module arm (TaskB median worse); all arms NOT_SUPPORTED. state_specific false → NOT_SPECIFIC; scalar effect false → NOT_BETTER_THAN_STATE; overall NOT_SUPPORTED.
- **Interpretation:** v23's STATE_R4 support was not robust to fresh seeds. Across v9/v20/v22/v23/v24, the small injection effects - positive or negative - are protocol- and seed-dependent generic perturbations of the shared circuit; none of capacity, phase coherence, learned projection or location variants yields a stable synchronization mechanism. TaskA is never retained. Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.
- **Preserved failures:** forward_diag absent (v2 inline diagnostics); analysis build referenced a v23 arm (v3 reused records and fixed that block); final print old key after analysis.json written (no artifact missing).

## Verification and artifacts

- Independent verifier `src/h16v24_verify_v3.py`: **PASS 6/6** (`experiments/h16_sync_coupled_v24/verification.json`):11 pre-run text hashes + dataset SHA256 `9f75234763a8c71f99ac9c6f8727c04adc9a2f044786c1dc490bf67d77f8f330`; archive31 files/544,976 bytes full hashes;15-run grid all ok; full replay all15 matches state dicts/metrics/diagnostics max diff0; asserts, summary, criteria, specificity, verdicts and ledger(15 new,prior2887,cumulative2902) recomputed.
- Code: `src/h16_sync_model_v24.py`, `src/h16v24_freeze.py`, `src/h16v24_runner.py`, `src/h16v24_runner_v2.py`, `src/h16v24_runner_v3.py`, `src/h16v24_archive_manifest.py`, `src/h16v24_verify.py`, `src/h16v24_verify_v2.py`, `src/h16v24_verify_v3.py`, reused frozen `src/h16_sync_model_v21.py`/`h16_sync_model.py`/`h10_arc_jepa_v2_model.py`; config `configs/h16_sync_coupled_v24.json`; prereg `preregistration/H16_SYNC_COUPLED_V24.md`; experiment `experiments/h16_sync_coupled_v24/`; external archive `~/ARC_Library/ARC_AOS_h16_sync_coupled_v24`.
- Limits: synthetic shared-basis three-task quadratic proxy, torch core width14 horizon6, state vs scalar-readout injection at rank4 (130 active) with state-side phase-broken and fixed-`P_inj` controls, 5 arms×3 fresh seeds, 6,000 sequential updates (2,000 per task), 6 parallel CPU workers; single-neuron ablation, boundary knockout and phase order/coupling proxies only; verifier replays full training trajectories; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
