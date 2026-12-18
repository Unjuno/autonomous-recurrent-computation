# H16/R18 sync mechanism v20 (fixed random injection projection per rank) — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H16_SYNC_COUPLED_V20.md`; experiment: `../experiments/h16_sync_coupled_v20/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H16_FIXED_PROJECTION_V1_SUPPORTED`** under the frozen rule, with **`H16_FIXED_INJ_LEARNED_PROJECTION_IRRELEVANT`** and **`H16_FIXED_INJ_RANK_MONOTONE`**. Only `FIXED_INJ_R8` met all criteria vs BASELINE (combined .71178 vs .95014); the learned injection projection is irrelevant (fixed R4 combined 1.0156 ≤ oscillator R4 1.3661, same unsupported status); phase-broken R4 ≈ oscillator R4. No arm passed TaskA. Independent verifier v2 PASS6/6 full replay max diff0; new attempts21; cumulative ledger2,839.

Fresh data seed2026131500, model seeds2026131501–1503. Two tasks (order_easy A, static B), modules active Phase2+eval only, torch core width14/horizon6; `FIXED_INJ_*` freeze `P_inj` (active sync params 18k+2 vs oscillator 32k+2, disclosed); construction asserts on `n_phase`, phase mode and `P_inj.requires_grad`.21 runs all ok.

## Results (medians over3 seeds)

| Arm (sync params) | A pass | B pass | A mean | B mean | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|
| BASELINE (0) | 0/3 | 3/3 | **1.8980** | 0.0027781 | 0.95014 | 53.7 |
| OSCILLATOR_R4 (130) | 0/3 | 3/3 | 2.7307 | 0.0014170 | 1.3661 | 70.0 |
| FIXED_INJ_R1 (34) | 0/3 | 3/3 | 2.1356 | 0.0026874 | 1.0690 | 66.9 |
| FIXED_INJ_R2 (66) | 0/3 | 3/3 | 2.1275 | 0.0027140 | 1.0651 | 66.7 |
| FIXED_INJ_R4 (130) | 0/3 | 3/3 | 2.0289 | 0.0023246 | 1.0156 | 67.7 |
| FIXED_INJ_R8 (258) | 0/3 | 3/3 | **1.4203** | **0.0016009** | **0.71178** | 68.9 |
| PHASE_BROKEN_R4 (130) | 0/3 | 3/3 | 2.7070 | 0.0015145 | 1.3540 | 66.5 |

- Criteria vs BASELINE: only FIXED_INJ_R8 all three true. learned_p_inj_irrelevant true (OSC_R4 and FIXED_R4 same status false; fixed combined ≤ osc). fixed rank monotone true. Overall requires any fixed supported AND learned irrelevant → SUPPORTED.
- **Interpretation:** gains track injection width/capacity and not the learned projection content (fixed R4 ≥ oscillator R4) nor phase coherence (broken R4 ≈ oscillator R4). TaskA never retained. Consistent with v10/v18/v19. Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.
- **Preserved failure:** `attempt1_verify_error.txt` (`len(runs)==15` literal; v2 fixed only that).

## Verification and artifacts

- Independent verifier `src/h16v20_verify_v2.py`: **PASS 6/6** (`experiments/h16_sync_coupled_v20/verification.json`):10 pre-run text hashes + dataset SHA256 `c855cc8d6507aecb6aa420bca6802660db23747d6b5174f153f38d814b54191c`; archive43 files/462,070 bytes full hashes;21-run grid all ok; full replay all21 matches state dicts/metrics/diagnostics max diff0; params, n_phase and P_inj freeze asserts, summary, criteria, verdicts and ledger(21 new,prior2818,cumulative2839) recomputed.
- Code: `src/h16_sync_model_v20.py`, `src/h16v20_freeze.py`, `src/h16v20_runner.py`, `src/h16v20_archive_manifest.py`, `src/h16v20_verify.py`, `src/h16v20_verify_v2.py`, reused frozen `src/h16_sync_model.py`/`src/h16_sync_model_v10.py`/`src/h10_arc_jepa_v2_model.py`; config `configs/h16_sync_coupled_v20.json`; prereg `preregistration/H16_SYNC_COUPLED_V20.md`; experiment `experiments/h16_sync_coupled_v20/`; external archive `~/ARC_Library/ARC_AOS_h16_sync_coupled_v20`.
- Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, torch core width14 horizon6, oscillator ranks 1/2/4/8, fixed-injection controls with 18k+2 active sync parameters (disclosed partial capacity match), phase-broken control at rank4, 7 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron ablation/boundary and phase proxies only; verifier replays full training trajectories and asserts wiring; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
