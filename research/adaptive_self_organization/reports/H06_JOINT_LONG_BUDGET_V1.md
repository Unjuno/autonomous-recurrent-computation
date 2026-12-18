# H06/R05/R12 joint long-budget training and gate-aware stopping v1 — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H06_JOINT_LONG_BUDGET_V1.md`; experiment: `../experiments/h06_joint_long_budget_v1/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** **`H06_JOINT_LONG_BUDGET_V1_SUPPORTED`** (thin): at 10,000 joint updates both-task test pass count rose 0→1 seeds and median combined test error fell .013014→.0051513 vs 5,000; only 1/3 seeds reached the both-validation gate. Gate-aware stopping was not efficient and half learning rate was worse. Independent verifier v4 PASS6/6 full training replay max diff0; new attempts12; cumulative ledger2,723.

Fresh data seed2026130700, model seeds2026130701–0703. Joint balanced `0.5 A + 0.5 B` every update on the plain torch core width14/horizon6 (196-param W); validation gates every250 updates; arms JOINT_5K, JOINT_10K, JOINT_GATE_STOP (stop at first both-gate, max10K), JOINT_10K_LR_HALF (lr.0005); batch32, clip1, gate.01, CPU single thread/run6 workers.12 runs all ok.

## Results (medians over3 seeds)

| Arm | Both-val pass | Updates run | A pass | A mean | B pass | B mean | Both test pass | Combined | cosAB | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| JOINT_5K (reference) | 0/3 | 5,000 | 0/3 | 0.018153 | 2/3 | 0.0055919 | 0/3 | 0.013014 | +0.311 | 99.0 |
| JOINT_10K | **1/3** | 10,000 | **1/3** | **0.0083272** | **3/3** | **0.0019204** | **1/3** | **0.0051513** | +0.052 | 196.0 |
| JOINT_GATE_STOP | **1/3** | 10,000 | 0/3 | 0.0083272 | 3/3 | 0.0019204 | 0/3 | 0.0051513 | +0.289 | 194.3 |
| JOINT_10K_LR_HALF | 0/3 | 10,000 | 0/3 | 0.015647 | 2/3 | 0.0040284 | 0/3 | 0.011093 | +0.347 | 191.7 |

- `JOINT_10K` meets both frozen conditions (both-pass 1>0, combined lower) → supported and overall supported. `JOINT_GATE_STOP` not supported and not efficient (median updates 10,000; one seed stopped at 8,250 at its final gate check with identical metrics). `JOINT_10K_LR_HALF` worse (both-val 0, combined .011093; half_lr_not_worse false).
- **Interpretation:** the 5K→10K improvement shows the earlier P1 near-miss was partly a **budget** effect for the aligned joint solution, but it is thin (one seed both-val at 10K, first-both-gate median censored) and reducing step size hurts, so it is not merely "more optimization of any kind". Gate-aware stopping has no leverage when the gate event is rare (1/9 runs). Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h06jl_verify_v4.py`: **PASS 6/6** (`experiments/h06_joint_long_budget_v1/verification.json`):10 pre-run text hashes + dataset SHA256 `10224e9174e6405634074e194bcac88c0f4529b7a0ebb94aa2283d1ee482d6f5`; archive25 files/367,024 bytes full hashes;12-run grid all ok; full replay all12 including gate checks matches first-both, updates run, both-val final, state dicts/metrics/diagnostics max diff0; summary, criteria, verdicts and ledger(12 new,prior2711,cumulative2723) recomputed.
- Code: `src/h06jl_freeze.py`, `src/h06jl_runner.py`, `src/h06jl_runner_v2.py`, `src/h06jl_runner_v3.py`, `src/h06jl_archive_manifest.py`, `src/h06jl_verify.py`, `src/h06jl_verify_v2.py`, `src/h06jl_verify_v3.py`, `src/h06jl_verify_v4.py`, reused frozen `src/h16_sync_model.py`; config `configs/h06_joint_long_budget_v1.json`; prereg `preregistration/H06_JOINT_LONG_BUDGET_V1.md`; experiment `experiments/h06_joint_long_budget_v1/`; external archive `~/ARC_Library/ARC_AOS_h06_joint_long_budget_v1`.
- Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 196 params, per-arm budgets 5,000/10,000/10,000-gate-stop/10,000-half-lr, 4 arms×3 fresh seeds, 6 parallel CPU workers; single-neuron ablation/boundary and one-point gradient diagnostics only; verifier replays full training trajectories including gate checks; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
