# H16/R18 sync mechanism v22 (readout-side controls) — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H16_SYNC_COUPLED_V22.md`; experiment: `../experiments/h16_sync_coupled_v22/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H16_READOUT_INJECTION_V1_NOT_SUPPORTED`**; **`H16_READOUT_NOT_SPECIFIC`** and **`H16_READOUT_NO_RANK_EFFECT`**. READOUT_R4 replicated its v21 positive (combined .96097 vs baseline 1.1393) but the readout-side phase-broken (.96178) and fixed-projection (1.0449) controls also met all criteria, so the effect is a generic rank-4 injected path, not synchronization or learned projection. Rank8 was worse on TaskA (2.4362; combined 1.2191). TaskA never passed (0/3). Independent verifier v2 PASS6/6 full replay max diff0; new attempts18; cumulative ledger2,872.

Fresh data seed2026131700, model seeds2026131701–1703. Readout-pair injection (h[12],h[13]) at rank4/8; phase-broken permuted observation; fixed P_inj freeze; asserts on rank, phase mode, location, P_inj.18 runs all ok.

## Results (medians over3 seeds)

| Arm (sync params) | A pass | B pass | A mean | B mean | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|
| BASELINE (0) | 0/3 | 3/3 | 2.2767 | 0.002425 | 1.1393 | 56.5 |
| READOUT_R4 (130) | 0/3 | 3/3 | 1.9205 | 0.0021823 | 0.96097 | 75.0 |
| READOUT_R4_BROKEN (130) | 0/3 | 3/3 | 1.9221 | 0.0022788 | 0.96178 | 73.4 |
| READOUT_R4_FIXED (130) | 0/3 | 3/3 | 2.0880 | 0.0018262 | 1.0449 | 69.2 |
| READOUT_R8 (258) | 0/3 | 3/3 | 2.4362 | 0.0012128 | 1.2191 | 69.9 |
| READOUT_R8_BROKEN (258) | 0/3 | 3/3 | 2.4808 | 0.0011977 | 1.2414 | 70.9 |

- Criteria vs BASELINE: R4, R4_BROKEN and R4_FIXED all meet retention+acquisition+composite → SUPPORTED; R8/R8_BROKEN fail retention. readout_specific false (controls supported) → NOT_SPECIFIC; rank effect false → NO_RANK_EFFECT; overall NOT_SUPPORTED.
- **Interpretation:** readout injection helps via the generic extra rank-4 path; phase coherence and learned projection are irrelevant (both controls match), and rank8 hurts A. This negatively resolves the v21 caveat. Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.
- **Preserved failure:** `attempt1_verify_error.txt` (`len(runs)==15` literal; v2 fixed only that).

## Verification and artifacts

- Independent verifier `src/h16v22_verify_v2.py`: **PASS 6/6** (`experiments/h16_sync_coupled_v22/verification.json`):11 pre-run text hashes + dataset SHA256 `02b969741517d742d07cc730fa2509f69ddbdd7eaec20252a93c05c163b0aca8`; archive37 files/443,029 bytes full hashes;18-run grid all ok; full replay all18 matches state dicts/metrics/diagnostics max diff0; params, asserts, summary, criteria, verdicts and ledger(18 new,prior2854,cumulative2872) recomputed.
- Code: `src/h16v22_freeze.py`, `src/h16v22_runner.py`, `src/h16v22_archive_manifest.py`, `src/h16v22_verify.py`, `src/h16v22_verify_v2.py`, reused frozen `src/h16_sync_model_v21.py`/`h16_sync_model.py`/`h10_arc_jepa_v2_model.py`; config `configs/h16_sync_coupled_v22.json`; prereg `preregistration/H16_SYNC_COUPLED_V22.md`; experiment `experiments/h16_sync_coupled_v22/`; external archive `~/ARC_Library/ARC_AOS_h16_sync_coupled_v22`.
- Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, torch core width14 horizon6, readout-pair injection at rank4/8 with phase-broken and fixed-projection controls, 6 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron ablation/boundary and phase proxies only; verifier replays full training trajectories and asserts wiring; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
