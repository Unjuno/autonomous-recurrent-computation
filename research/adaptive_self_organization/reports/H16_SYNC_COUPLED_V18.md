# H16/R18 sync mechanism v18 (capacity-matched injection-shape controls) — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H16_SYNC_COUPLED_V18.md`; experiment: `../experiments/h16_sync_coupled_v18/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H16_INJECTION_SHAPE_V1_NOT_SUPPORTED`**; **`H16_INJECTION_ANY_RANK4_NOT_SUPPORTED`**. No module arm beat BASELINE on the frozen criteria (all `H16V18_*_NOT_SUPPORTED`), and the oscillator, frozen-phase (61 active), fixed-random phase (61 active) and phase-broken variants are nearly identical to each other, so no effect is specific to learned oscillatory phase dynamics or coherence. Independent verifier v2 PASS6/6 full replay max diff0; new attempts15; cumulative ledger2,780.

Fresh data seed2026131200, model seeds2026131201–1203. Two tasks (order_easy A, static B), modules active Phase2+eval only, torch core width14/horizon6. Frozen controls: `FROZEN_PHASE_OSC` (omega/kappa/theta0/dt/P_obs frozen), `RANDOM_PHASE` (fixed random phase sequence; only alpha/gate/P_inj learnable). Construction asserts map arms to modules and check 61 active sync parameters for both controls.15 runs all ok.

## Results (medians over3 seeds)

| Arm (active sync params) | A pass | B pass | A mean | B mean | Combined | Order | Target err | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE (0) | 0/3 | 3/3 | **3.0189** | 0.0019239 | **1.5099** | — | — | 53.3 |
| OSCILLATOR (130) | 0/3 | 3/3 | 3.1530 | 0.0017005 | 1.5769 | 0.9122 | 0.6247 | 70.0 |
| FROZEN_PHASE_OSC (61) | 0/3 | 3/3 | 3.1239 | 0.0017356 | 1.5624 | 0.9170 | 0.6493 | 62.2 |
| RANDOM_PHASE (61) | 0/3 | 3/3 | 3.1216 | 0.0016720 | 1.5612 | 0.9139 | 0.6422 | 56.9 |
| PHASE_BROKEN (130) | 0/3 | 3/3 | 3.1621 | 0.0017153 | 1.5814 | 0.8898 | 0.5394 | 59.9 |

- Criteria vs BASELINE: retention false all; acquisition true all; composite false all → all NOT_SUPPORTED. Oscillator-specific requires OSCILLATOR supported → NOT_SUPPORTED; any-rank4 requires a control supported → NOT_SUPPORTED.
- **Interpretation:** with equal active capacity (61) and identical injection form, frozen-phase and random-phase controls are indistinguishable from the full oscillator and from the phase-broken control (combined 1.56–1.58, order .89–.92). The small effect is a generic rank-4 injection perturbation (slightly improves B, slightly hurts A/combined), not synchronization. This closes the injection-shape question negatively. Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.
- **Preserved failures:** `attempt1_runner_error.txt` (missed replacement made the first v18 runner the v10 runner; it overwrote v10 archive files with byte-identical deterministic content and crashed; frozen v1 restored to its manifested hash; correct runner rebuilt), `attempt2_runner_error.txt` (span replacement deleted phase_flags; v3/v2 restored it).
- **Next hypotheses:** injection rank sweep; readout vs state injection; learned per-step schedule without phase; phase-locking as predictor where phases carry information.

## Verification and artifacts

- Independent verifier `src/h16v18_verify_v2.py`: **PASS 6/6** (`experiments/h16_sync_coupled_v18/verification.json`):10 pre-run text hashes + dataset SHA256 `4972e9f1b05113be1615c34eb85f343e9c24a28b88e5ca1adb1307a3a11f4561`; archive31 files/418,778 bytes full hashes;15-run grid all ok; full replay all15 matches active-param counts, state dicts, metrics and diagnostics max diff0; summary, criteria, verdicts and ledger(15 new,prior2765,cumulative2780) recomputed.
- Code: `src/h16_sync_model_v18.py`, `src/h16v18_freeze.py`, `src/h16v18_runner.py` (frozen v1, restored to manifested hash), `src/h16v18_runner_v2.py`, `src/h16v18_runner_v3.py`, `src/h16v18_archive_manifest.py`, `src/h16v18_verify.py` (frozen), `src/h16v18_verify_v2.py`, reused frozen `src/h16_sync_model.py`/`src/h10_arc_jepa_v2_model.py`; config `configs/h16_sync_coupled_v18.json`; prereg `preregistration/H16_SYNC_COUPLED_V18.md`; experiment `experiments/h16_sync_coupled_v18/`; external archive `~/ARC_Library/ARC_AOS_h16_sync_coupled_v18`.
- Limits: synthetic shared-basis order_easy/static two-task proxy, torch core width14 horizon6, oscillator variants with 130 or 61 active sync parameters, 5 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron ablation/boundary and phase proxies only; verifier replays full training trajectories and asserts module wiring; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
