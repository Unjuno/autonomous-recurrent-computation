# H16/R18 sync mechanism v23 (readout injection on three-task retention) — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H16_SYNC_COUPLED_V23.md`; experiment: `../experiments/h16_sync_coupled_v23/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H16_READOUT_INJECTION_V1_NOT_SUPPORTED`**; **`H16_READOUT_NOT_SPECIFIC`**. On the three-task A→B→C protocol `READOUT_R4` was not supported (combined 2.4160 vs baseline 2.0542; A/B medians worse), as were its readout-side phase-broken (2.3526) and fixed-`P_inj` (1.9812) controls; only `STATE_R4` (full-state injection, combined 1.3605) met all criteria. All arms pass only TaskC (A/B 0/3), so support is relative-median only. Independent verifier v2 PASS6/6 full replay max diff0; new attempts15; cumulative ledger2,887.

Fresh data seed2026131800, model seeds2026131801–1803. Three quadratic tasks, A→B→C at 2,000 updates each, modules active Phase2+eval, torch core width14/horizon6, rank4 (130 params), readout mask h[12],h[13]; `ARM_SPEC` with asserts.15 runs all ok.

## Results (medians over3 seeds)

| Arm (sync params) | A pass | B pass | C pass | A mean | B mean | C mean | All-3 | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE (0) | 0/3 | 0/3 | 3/3 | 2.7118 | 3.2194 | 0.0039031 | 0 | 2.0542 | 65.4 |
| READOUT_R4 (130) | 0/3 | 0/3 | 3/3 | 2.8836 | 3.9604 | 0.0017611 | 0 | 2.4160 | 94.4 |
| READOUT_R4_BROKEN (130) | 0/3 | 0/3 | 3/3 | 2.7631 | 4.1747 | 0.0016724 | 0 | 2.3526 | 97.2 |
| READOUT_R4_FIXED (130) | 0/3 | 0/3 | 3/3 | 2.9257 | 2.8183 | 0.0022915 | 0 | 1.9812 | 91.4 |
| STATE_R4 (130) | 0/3 | 0/3 | 3/3 | **1.9856** | **2.0932** | 0.0024593 | 0 | **1.3605** | 82.4 |

- Criteria vs BASELINE: only STATE_R4 all three true. readout_specific false (READOUT_R4 not supported) → NOT_SPECIFIC; overall NOT_SUPPORTED.
- **Interpretation:** on three tasks the readout-pair injection does not help while full-state injection does (relative medians), reversing the v21 two-task ranking; with v22 this indicates protocol- and seed-dependent generic perturbation rather than a stable sync mechanism. Absolute A/B gates never met. Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.
- **Preserved failures:** `attempt1_runner_error.txt` (`forward_diag` missing on v21 model; v2 inline diagnostics with local phi import), `attempt2_runner_error.txt` (final print old key after analysis saved; no artifact missing).

## Verification and artifacts

- Independent verifier `src/h16v23_verify_v2.py`: **PASS 6/6** (`experiments/h16_sync_coupled_v23/verification.json`):11 pre-run text hashes + dataset SHA256 `d5bc179efb033a96a2b30521d47b24a9193bbc16c882732dde97097b5a17616f`; archive31 files/544,824 bytes full hashes;15-run grid all ok; full replay all15 matches state dicts/metrics/diagnostics max diff0; asserts, summary, criteria, verdicts and ledger(15 new,prior2872,cumulative2887) recomputed.
- Code: `src/h16v23_freeze.py`, `src/h16v23_runner.py`, `src/h16v23_runner_v2.py`, `src/h16v23_archive_manifest.py`, `src/h16v23_verify.py`, `src/h16v23_verify_v2.py`, reused frozen `src/h16_sync_model_v21.py`/`h16_sync_model.py`/`h10_arc_jepa_v2_model.py`; config `configs/h16_sync_coupled_v23.json`; prereg `preregistration/H16_SYNC_COUPLED_V23.md`; experiment `experiments/h16_sync_coupled_v23/`; external archive `~/ARC_Library/ARC_AOS_h16_sync_coupled_v23`.
- Limits: synthetic shared-basis three-task quadratic proxy, torch core width14 horizon6, readout-pair injection masks to h[12],h[13], rank4 (130 active) with phase-broken and fixed-`P_inj` readout controls plus full-state injection, 5 arms×3 fresh seeds, 6,000 sequential updates (2,000 per task), 6 parallel CPU workers; single-neuron ablation, boundary knockout and phase order/coupling proxies only; verifier replays full training trajectories; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
