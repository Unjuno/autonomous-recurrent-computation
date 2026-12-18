# H06/R05/R12 gradient balancing vs conflict projection v1 (P4 test)

Status: **COMPLETE — overall `H06_GRADIENT_BALANCING_V1_NOT_SUPPORTED`; `H06_P4_PREDICTION_NOT_SUPPORTED` under the frozen rule. No arm increased both-task gate pass count above PLAIN_AVG (all 0–1 seeds; pass count never strictly greater than 0), so no arm is SUPPORTED even where combined median improved. Informative medians: `GRAD_BALANCE` had the best combined error (.0066114 vs .011339, one TaskA seed passing .0054488) but lost TaskB; `PCGRAD` lowered both A (.013913 vs .015446) and B (.0074592 vs .0096) medians yet no both-pass; `LOSS_NORM` kept TaskA perfectly (3/3 pass, median 4.34e-5) but destroyed TaskB (2.247). Final cosAB was positive in all except LOSS_NORM (−.093) and PCGRAD did not help more than balancing. Independent verifier PASS 6/6 full training replay max diff 0.** New learning attempts **15** (5 arms ×3 fresh seeds); cumulative ledger **2,681** under user-authorized no-fixed-cap phase.

Fresh data seed `2026130400`, model seeds `2026130401–0403`. Plain ARC-style torch core width14/horizon6/fixed readout, W only (196 params), task-channel input; both tasks every update for 5,000 updates, Adam lr0.001, batch32, clip1, gate .01; per update gA and gB computed separately via `torch.autograd.grad`, combined per arm: PLAIN_AVG, PCGRAD (symmetric projection only if dot<0), GRAD_BALANCE (unit-norm average), LOSS_NORM (divide by loss EMA), A_DOMINANT (2/3 A). TaskA evaluated at update 3,000. 15 runs all `ok`.

## Results (medians over 3 seeds)

| Arm | P1 A pass | Final A pass | A mean | Final B pass | B mean | Combined | cosAB | min angle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PLAIN_AVG | 0/3 | 0/3 | 0.015446 | 1/3 | 0.0096 | 0.011339 | +0.331 | 80.5° |
| PCGRAD | 0/3 | 0/3 | 0.013913 | 1/3 | 0.0074592 | 0.010686 | +0.386 | 70.8° |
| GRAD_BALANCE | 0/3 | 1/3 | 0.0054488 | 0/3 | 0.007774 | **0.0066114** | +0.056 | 79.7° |
| LOSS_NORM | **3/3** | **3/3** | **4.3391e-05** | 0/3 | 2.2469 | 1.1235 | −0.093 | 81.4° |
| A_DOMINANT | 0/3 | 0/3 | 0.010086 | 0/3 | 0.013051 | 0.011476 | +0.110 | 83.7° |

- **Frozen criteria vs PLAIN_AVG** (both-pass count strictly greater AND combined median lower): both-pass count is 0 or 1 and never strictly greater than PLAIN_AVG's, so `both_pass_superior` is false for all; `combined_lower` true only for PCGRAD and GRAD_BALANCE. All `H06GB_*_NOT_SUPPORTED`. P4 predicts balancing (GRAD_BALANCE/LOSS_NORM) helps while PCGRAD does not; neither balancing arm is supported → `H06_P4_PREDICTION_NOT_SUPPORTED`; overall `H06_GRADIENT_BALANCING_V1_NOT_SUPPORTED`.
- **Partial evidence for P4's spirit:** PCGRAD's cosine was already positive at the end (+.331), so its projection rarely triggers, and it behaves close to plain averaging (combined .010686 vs .011339). Balancing helps combined error more (.0066114) but trades TaskB away. LOSS_NORM's loss-scale normalization is the only rule that fully retains TaskA (3/3) yet it collapses TaskB.
- **Interpretation:** at this width/budget, gradient reweighting reshapes the A/B tradeoff but cannot satisfy both strict gates; P4's magnitude-domination idea yields the best combined error for GRAD_BALANCE while P4's formal criterion fails. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.

## Verification and limits

Independent verifier `h06gb_verify.py`: **PASS 6/6**. Pre-run manifest10 text hashes+dataset SHA256 `54dbd217ac21b2cdf83bb7533ecbd8c0587f8330d8b72f3096606cd2a24c53e1`; archive31 files / 383,906 bytes full hashes (data1, records15, checkpoints15); 15-run grid all `ok`; verifier replays all5,000 updates per run (both task draws, separate gradients, per-arm combination, loss EMA), matches Phase1 metrics, final state dicts, metrics, diagnostics max diff0; summary, criteria, verdicts and ledger(15 new, prior2666, cumulative2681) recomputed. Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 196-param W, 5,000 joint updates, 5 arms×3 fresh seeds, 6 parallel CPU workers; identical per-task sample counts; single-neuron ablation/boundary and one-point gradient diagnostics only; verifier replays full training trajectories; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
