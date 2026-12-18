# H16/R18 sync mechanism v19 (injection rank sweep) — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H16_SYNC_COUPLED_V19.md`; experiment: `../experiments/h16_sync_coupled_v19/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H16_RANK_SWEEP_V1_NOT_SUPPORTED`** with `H16_RANK_ANY_SUPPORTED` and `H16_RANK_NOT_MONOTONE`. Ranks 4 and 8 met the frozen criteria vs BASELINE (combined 1.0493/1.4716 vs 1.7992) but ranks 1–2 did not (1.8026/1.9885), and the phase-broken rank-8 control also met criteria (1.4412, better than real rank8) - so gains track injection capacity, not phase coherence. TaskA never passed (0/3 all arms). Independent verifier v2 PASS6/6 full replay max diff0; new attempts18; cumulative ledger2,798.

Fresh data seed2026131300, model seeds2026131301–1303. Two tasks (order_easy A, static B), modules active Phase2+eval only, torch core width14/horizon6; `n_phase` sets injection rank (34/66/130/258 sync params for ranks 1/2/4/8); explicit `ARM_MODULE` mapping with asserts on `n_phase` and phase mode.18 runs all ok.

## Results (medians over3 seeds)

| Arm (sync params) | A pass | B pass | A mean | B mean | Combined | Order | Target err | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE (0) | 0/3 | 3/3 | 3.5969 | 0.0016028 | 1.7992 | — | — | 53.7 |
| SYNC_R1 (34) | 0/3 | 3/3 | 3.6041 | 0.0011851 | 1.8026 | 1.000 | 0.686 | 56.0 |
| SYNC_R2 (66) | 0/3 | 3/3 | 3.9761 | 0.0010127 | 1.9885 | 0.768 | 0.459 | 57.5 |
| SYNC_R4 (130) | 0/3 | 3/3 | **2.0974** | 0.0011067 | **1.0493** | 0.812 | 0.542 | 66.8 |
| SYNC_R8 (258) | 0/3 | 3/3 | 2.9418 | 0.0014141 | 1.4716 | 0.882 | 0.553 | 79.3 |
| SYNC_BROKEN_R8 (258) | 0/3 | 3/3 | 2.8815 | **0.00087893** | **1.4412** | 0.871 | 0.548 | 80.0 |

- Criteria vs BASELINE: R4/R8 all three true → SUPPORTED; R1/R2 retention/composite false → NOT_SUPPORTED; BROKEN_R8 all three true → SUPPORTED.
- Rank tests: `rank_monotone_benefit` false (R1 1.8026 < R2 1.9885); `any_rank_supported` true → overall NOT_SUPPORTED (requires both).
- **Interpretation:** wider injection (ranks4–8) improves combined error in this seed set with rank4 best, but the effect is non-monotone and the phase-broken rank-8 control is at least as good as the real rank-8 oscillator - consistent with injection width/capacity, not synchronization. TaskA is never retained. Consistent with v10/v18. Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.
- **Preserved failure:** `attempt1_verify_error.txt` (`len(runs)==15` literal; v2 fixed only that).

## Verification and artifacts

- Independent verifier `src/h16v19_verify_v3.py`: **PASS 6/6** (`experiments/h16_sync_coupled_v19/verification.json`):10 pre-run text hashes + dataset SHA256 `7f56fa6f8cf6558fa944402ad11190366b6b5ea047f3c6940e64682c5d709e9b`; archive37 files/440,376 bytes full hashes;18-run grid all ok; full replay all18 matches state dicts/metrics/diagnostics max diff0; params, n_phase asserts, summary, rank tests, verdicts and ledger(18 new,prior2780,cumulative2798) recomputed.
- Code: `src/h16v19_freeze.py`, `src/h16v19_runner.py`, `src/h16v19_archive_manifest.py`, `src/h16v19_verify.py`, `src/h16v19_verify_v3.py`, reused frozen `src/h16_sync_model.py`/`src/h16_sync_model_v10.py`/`src/h10_arc_jepa_v2_model.py`; config `configs/h16_sync_coupled_v19.json`; prereg `preregistration/H16_SYNC_COUPLED_V19.md`; experiment `experiments/h16_sync_coupled_v19/`; external archive `~/ARC_Library/ARC_AOS_h16_sync_coupled_v19`.
- Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, torch core width14 horizon6, oscillator ranks 1/2/4/8 (34–258 sync parameters), phase-broken control at rank8, 6 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron ablation/boundary and phase proxies only; verifier replays full training trajectories and asserts wiring; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
