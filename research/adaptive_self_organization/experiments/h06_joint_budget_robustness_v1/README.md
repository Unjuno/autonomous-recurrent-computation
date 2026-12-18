# H06/R05/R12 joint-budget robustness v1

Status: **COMPLETE — `H06_JOINT_BUDGET_ROBUSTNESS_V1_SUPPORTED`: the thin 10K both-gate success replicates on four fresh seeds. Strict .01 gate: JOINT_10K both-val 2/4 (both-test 2/4), JOINT_20K 3/4 (both-test 3/4); at epsilon 0.02 (and 0.05) BOTH 10K and 20K reach both-val on 4/4 seeds. JOINT_20K was SUPPORTED over 10K (both-test 3 vs 2, combined .0017306 vs .0034765). Per-task loss normalization was NOT_SUPPORTED: it perfects TaskA (4/4, median 2.41e-5) while destroying TaskB (0/4, 1.7777, combined .88885). Independent verifier PASS 6/6 full training replay including gate checks max diff 0.** New learning attempts **12** (3 arms ×4 fresh seeds); cumulative ledger **2,735** under user-authorized no-fixed-cap phase.

Fresh data seed `2026130800`, model seeds `2026130801–0804`. TaskA order_easy, TaskB static mixer; balanced joint `0.5 A + 0.5 B` every update on the plain torch core width14/horizon6 (196-param W); validation gates every 250 updates; arms JOINT_10K, JOINT_20K, JOINT_10K_LOSS_NORM (loss divided by per-task EMA scales). batch32, clip1, gate .01, CPU single thread/run6 workers. 12 runs all `ok`.

## Results (medians over 4 seeds)

| Arm | Both-val pass (/4) | A pass | A mean | B pass | B mean | Both test pass (/4) | Combined | EPS .02 both-val | cosAB | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| JOINT_10K (reference) | 2/4 | 2/4 | 0.0047799 | 4/4 | 0.0021731 | 2/4 | 0.0034765 | **4/4** | +0.283 | 198.4 |
| JOINT_20K | **3/4** | **3/4** | **0.0021116** | 4/4 | **0.0014599** | **3/4** | **0.0017306** | **4/4** | +0.007 | 395.0 |
| JOINT_10K_LOSS_NORM | 0/4 | **4/4** | **2.4133e-05** | **0/4** | 1.7777 | 0/4 | 0.88885 | 0/4 | +0.004 | 196.6 |

- **Frozen criteria:** `10K_robust` true (2≥2/4) → overall **SUPPORTED**. `JOINT_20K` both-pass superior (3>2) and combined lower → `H06RB_JOINT_20K_SUPPORTED`. `JOINT_10K_LOSS_NORM` both-pass not superior and combined not lower → `H06RB_JOINT_10K_LOSS_NORM_NOT_SUPPORTED`.
- **Epsilon-gate tolerance (descriptive):** at 0.02 and 0.05, JOINT_10K and JOINT_20K both reach both-val 4/4, while loss-norm stays 0/4. So the strict-gate 2/4 is a margin issue: all four fresh seeds are within twice the gate on both validation tasks.
- **Interpretation:** the v13 thin success is robust in the sense that all seeds nearly pass and a majority pass strictly at 10K, and 20K improves further; per-task loss normalization fails badly by over-fitting TaskA. cosAB is near zero for the 20K and loss-norm arms despite better A, so alignment is not required for joint retention here. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.
- **Next hypotheses:** epsilon-tolerance preregistered as a separate criterion; seed-level factors (initial W spectra) predicting both-gate; even longer budgets; replay buffer capacity; per-task loss normalization with a B floor.

## Verification and limits

Independent verifier `h06rb_verify.py`: **PASS 6/6**. Pre-run manifest10 text hashes+dataset SHA256 `85160daa979944a8d34df685548cb9c206cfb87817cf815c87c98136b5746f37`; archive25 files / 370,281 bytes full hashes (data1, records12, checkpoints12); 12-run grid all `ok`; verifier replays every run for its full budget including 250-update gate checks, matches first-both, updates run, both-val final, epsilon-gate flags, state dicts, metrics and diagnostics max diff0; summary, criteria, verdicts, epsilon counts and ledger(12 new, prior2723, cumulative2735) recomputed. Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 196 params, budgets 10K/20K/10K-loss-norm, 3 arms×4 fresh seeds, 6 parallel CPU workers; single-neuron ablation/boundary and one-point gradient diagnostics only; verifier replays full training trajectories including gate checks; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
