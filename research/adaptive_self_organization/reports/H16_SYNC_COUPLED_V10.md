# H16/R18 sync mechanism v10 (identical-shape linear-relaxation control, P3) — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H16_SYNC_COUPLED_V10.md`; experiment: `../experiments/h16_sync_coupled_v10/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H16_SYNC_COUPLING_V10_NOT_SUPPORTED`**; **`H16_P3_PREDICTION_NOT_SUPPORTED`** (no oscillator gain existed to explain; all module arms failed retention vs baseline). Independent verifier PASS6/6 full replay max diff0; new attempts15; cumulative ledger2,711.

Fresh data seed2026130600, model seeds2026130601–0603. Two tasks (order_easy A, static B), Phase1 A2,500 + Phase2 B2,500, modules active Phase2+eval only. Arms: BASELINE; OSCILLATOR (v1 sync,130 params); LINEAR_COUPLING (same tensors/shapes/130 params but phase update `θ←θ+dt(ω+κ(obs−θ))` and injection `α⊙θ`, no sin/cos); PHASE_BROKEN (permuted obs); CUT (detached zero injection). Torch core width14/horizon6, batch32 lr.001 clip1 gate .01, CPU single thread/run6 workers.15 runs all ok.

## Results (medians over3 seeds)

| Arm (params) | A pass | B pass | A mean | B mean | Combined | Order | Target err | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE (196) | 0/3 | 3/3 | **3.1583** | 0.0030461 | **1.5804** | — | — | 52.3 |
| OSCILLATOR (326) | 0/3 | 3/3 | 3.6587 | 0.0017979 | 1.8303 | 0.8911 | 0.5669 | 68.7 |
| LINEAR_COUPLING (326) | 0/3 | 3/3 | 3.2013 | 0.0025755 | 1.6020 | 0.8615 | 0.5992 | 67.0 |
| PHASE_BROKEN (326) | 0/3 | 3/3 | 3.6680 | 0.0018109 | 1.8349 | 0.8852 | 0.5693 | 70.8 |
| CUT (326) | 0/3 | 3/3 | 3.1583 | 0.0030461 | 1.5804 | 0.9152 | 0.6476 | 52.4 |

- Criteria vs BASELINE: retention false all module arms; acquisition true; composite false → all NOT_SUPPORTED. P3 requires a gain and LINEAR supported with both controls unsupported → no gain → P3 NOT_SUPPORTED; overall NOT_SUPPORTED.
- **Shape-controlled read:** OSCILLATOR ≈ PHASE_BROKEN (combined 1.8303 vs 1.8349) → coherent phase tracking is irrelevant; CUT is bit-identical to BASELINE → the small effects require injection; LINEAR_COUPLING is least harmful (1.6020). Injection slightly hurts A and helps B medians regardless of oscillatory form, consistent with a generic perturbation/capacity path rather than a clock.
- Provenance note: frozen manifest lists the base `src/h16_sync_model_v5.py` but not the thin `src/h16_sync_model_v10.py` subclass (committed, fully determined by base + preregistered definition).
- Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h16v10_verify.py`: **PASS 6/6** (`experiments/h16_sync_coupled_v10/verification.json`):10 pre-run text hashes + dataset SHA256 `eb328a4340735e9c4e069a928980df1584586ecb3eb54e717626c6d00c64231c`; archive31 files/416,461 bytes full hashes;15-run grid all ok; full two-phase replay all15 matches state dicts/metrics/diagnostics max diff0; params, summary, criteria, verdicts and ledger(15 new,prior2696,cumulative2711) recomputed.
- Code: `src/h16_sync_model_v10.py`, `src/h16v10_freeze.py`, `src/h16v10_runner.py`, `src/h16v10_archive_manifest.py`, `src/h16v10_verify.py`, reused frozen `src/h16_sync_model.py`/`src/h10_arc_jepa_v2_model.py`; config `configs/h16_sync_coupled_v10.json`; prereg `preregistration/H16_SYNC_COUPLED_V10.md`; experiment `experiments/h16_sync_coupled_v10/`; external archive `~/ARC_Library/ARC_AOS_h16_sync_coupled_v10`.
- Limits: synthetic shared-basis order-easy/static two-task proxy, torch core width14 horizon6, one 4-phase 130-param oscillator or identical-shape linear control, 5 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; module arms active Phase2+eval only; single-neuron ablation/boundary/phase proxies only; verifier replays full training trajectories; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
