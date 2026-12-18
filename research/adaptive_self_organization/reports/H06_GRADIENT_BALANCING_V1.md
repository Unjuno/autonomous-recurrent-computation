# H06/R05/R12 gradient balancing vs conflict projection v1 (P4 test) — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H06_GRADIENT_BALANCING_V1.md`; experiment: `../experiments/h06_gradient_balancing_v1/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_GRADIENT_BALANCING_V1_NOT_SUPPORTED`**; **`H06_P4_PREDICTION_NOT_SUPPORTED`** under the frozen rule (no balancing arm supported). Independent verifier PASS6/6 full replay max diff0; new attempts15; cumulative ledger2,681.

Fresh data seed2026130400, model seeds2026130401–0403. Plain torch core width14/horizon6, W-only196 params; both tasks every update for5,000 updates; separate gA,gB via autograd then combination: PLAIN_AVG, PCGRAD (project only if dot<0), GRAD_BALANCE (unit-norm average), LOSS_NORM (loss-EMA normalization), A_DOMINANT (2/3 A). TaskA checkpoint at update3000.15 runs all ok.

## Results (medians over3 seeds)

| Arm | P1 A pass | Final A pass | A mean | Final B pass | B mean | Combined | cosAB | min angle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PLAIN_AVG | 0/3 | 0/3 | 0.015446 | 1/3 | 0.0096 | 0.011339 | +0.331 | 80.5° |
| PCGRAD | 0/3 | 0/3 | 0.013913 | 1/3 | 0.0074592 | 0.010686 | +0.386 | 70.8° |
| GRAD_BALANCE | 0/3 | 1/3 | 0.0054488 | 0/3 | 0.007774 | **0.0066114** | +0.056 | 79.7° |
| LOSS_NORM | **3/3** | **3/3** | **4.3391e-05** | 0/3 | 2.2469 | 1.1235 | −0.093 | 81.4° |
| A_DOMINANT | 0/3 | 0/3 | 0.010086 | 0/3 | 0.013051 | 0.011476 | +0.110 | 83.7° |

- Frozen criteria vs PLAIN_AVG (both-pass strictly greater AND combined lower): both-pass never strictly greater (0–1 vs 0) → all NOT_SUPPORTED; combined lower only PCGRAD/GRAD_BALANCE. P4 (balancing helps, PCGrad not) → NOT_SUPPORTED; overall NOT_SUPPORTED.
- **Partial evidence:** final cosAB is positive (+.331) under plain averaging, so PCGrad's projection rarely fires and it behaves near plain average (combined .010686 vs .011339, both medians A/B lower but no both-pass). GRAD_BALANCE gives the best combined error (.0066114, one A seed passing) but loses B. LOSS_NORM alone fully retains A (3/3, 4.3e-5) yet collapses B (2.247).
- **Interpretation:** gradient reweighting reshapes the A/B tradeoff but cannot satisfy both strict gates at this width/budget; the magnitude-domination idea yields the best combined error for GRAD_BALANCE while the formal P4 criterion fails. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h06gb_verify.py`: **PASS 6/6** (`experiments/h06_gradient_balancing_v1/verification.json`):10 pre-run text hashes + dataset SHA256 `54dbd217ac21b2cdf83bb7533ecbd8c0587f8330d8b72f3096606cd2a24c53e1`; archive31 files/383,906 bytes full hashes;15-run grid all ok; full replay all15 matches state dicts/metrics/diagnostics max diff0; summary, criteria, verdicts and ledger(15 new,prior2666,cumulative2681) recomputed.
- Code: `src/h06gb_freeze.py`, `src/h06gb_runner.py`, `src/h06gb_archive_manifest.py`, `src/h06gb_verify.py`, reused frozen `src/h16_sync_model.py` (plain core) and `src/h10_arc_jepa_v2_model.py` (phi); config `configs/h06_gradient_balancing_v1.json`; prereg `preregistration/H06_GRADIENT_BALANCING_V1.md`; experiment `experiments/h06_gradient_balancing_v1/`; external archive `~/ARC_Library/ARC_AOS_h06_gradient_balancing_v1`.
- Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 196-param W, 5,000 joint updates, 5 arms×3 fresh seeds, 6 parallel CPU workers; identical per-task sample counts; single-neuron ablation/boundary and one-point gradient diagnostics only; verifier replays full training trajectories; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
