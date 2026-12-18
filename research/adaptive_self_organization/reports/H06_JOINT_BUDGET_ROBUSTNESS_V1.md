# H06/R05/R12 joint-budget robustness v1 — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H06_JOINT_BUDGET_ROBUSTNESS_V1.md`; experiment: `../experiments/h06_joint_budget_robustness_v1/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** **`H06_JOINT_BUDGET_ROBUSTNESS_V1_SUPPORTED`** (`10K_robust` true: 2/4 fresh seeds both-val at strict .01, 4/4 at epsilon .02; 20K improves to 3/4 strict, 4/4 at .02) and **`H06RB_JOINT_20K_SUPPORTED`**; **`H06RB_JOINT_10K_LOSS_NORM_NOT_SUPPORTED`**. Independent verifier PASS6/6 full replay incl gate checks max diff0; new attempts12; cumulative ledger2,735.

Fresh data seed2026130800, model seeds2026130801–0804. Balanced joint `0.5 A + 0.5 B` on the plain torch core width14/horizon6 (196-param W); validation gates every 250 updates; arms JOINT_10K (10,000), JOINT_20K (20,000), JOINT_10K_LOSS_NORM (10,000, per-task EMA loss scales); batch32, clip1, gate .01, CPU single thread/run6 workers.12 runs all ok.

## Results (medians over4 seeds)

| Arm | Both-val pass (/4) | A pass | A mean | B pass | B mean | Both test pass (/4) | Combined | EPS .02 both-val | cosAB | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| JOINT_10K (reference) | 2/4 | 2/4 | 0.0047799 | 4/4 | 0.0021731 | 2/4 | 0.0034765 | **4/4** | +0.283 | 198.4 |
| JOINT_20K | **3/4** | **3/4** | **0.0021116** | 4/4 | **0.0014599** | **3/4** | **0.0017306** | **4/4** | +0.007 | 395.0 |
| JOINT_10K_LOSS_NORM | 0/4 | **4/4** | **2.4133e-05** | **0/4** | 1.7777 | 0/4 | 0.88885 | 0/4 | +0.004 | 196.6 |

- `10K_robust` true (≥2/4) → overall SUPPORTED; JOINT_20K both-pass superior (3>2) and combined lower → SUPPORTED; LOSS_NORM neither → NOT_SUPPORTED.
- **Epsilon-gate descriptive:** at .02/.05, 10K and 20K are 4/4 both-val, loss-norm 0/4 → the strict 2/4 is a margin effect (all fresh seeds within 2× gate).
- **Interpretation:** v13's thin success replicates in the majority and extends at 20K; loss normalization is a trap (A perfect, B destroyed). cosAB near zero for 20K/loss-norm despite better A → alignment is not required for joint retention here. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h06rb_verify.py`: **PASS 6/6** (`experiments/h06_joint_budget_robustness_v1/verification.json`):10 pre-run text hashes + dataset SHA256 `85160daa979944a8d34df685548cb9c206cfb87817cf815c87c98136b5746f37`; archive25 files/370,281 bytes full hashes;12-run grid all ok; full replay all12 including gate checks matches first-both/updates/both-val/epsilon flags/state dicts/metrics/diagnostics max diff0; summary, criteria, verdicts, epsilon counts and ledger(12 new,prior2723,cumulative2735) recomputed.
- Code: `src/h06rb_freeze.py`, `src/h06rb_runner.py`, `src/h06rb_archive_manifest.py`, `src/h06rb_verify.py`, reused frozen `src/h16_sync_model.py`; config `configs/h06_joint_budget_robustness_v1.json`; prereg `preregistration/H06_JOINT_BUDGET_ROBUSTNESS_V1.md`; experiment `experiments/h06_joint_budget_robustness_v1/`; external archive `~/ARC_Library/ARC_AOS_h06_joint_budget_robustness_v1`.
- Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 196 params, budgets 10K/20K/10K-loss-norm, 3 arms×4 fresh seeds, 6 parallel CPU workers; single-neuron ablation/boundary and one-point gradient diagnostics only; verifier replays full training trajectories including gate checks; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
