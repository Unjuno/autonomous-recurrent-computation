# H06/R05/R12 gate-triggered replay intensification v1

Status: **COMPLETE — overall `H06_GATE_TRIGGERED_REPLAY_V1_SUPPORTED` (`H06_GATE_ANY_SUPPORTED`): the closed-loop schedule `GATE_R1` (replay off while TaskB's validation gate is unmet, replay ratio 1 once it passes) beat fixed replay `REPLAY_R1` on all three frozen criteria - retention (A 0.0043438, 2/3 pass, vs 0.004569, 1/3), acquisition preserved (B 0.0018533 vs 0.0020368, 3/3 both), composite (combined 0.0030985 vs 0.0033029). It used replay in 63% of Phase2 blocks. `GATE_R4` (retention 0.0039813 better but B 0.004582 worse) and `GATE_R8` (A 0.029656, B 2/3) were NOT_SUPPORTED. No-replay reference: A 2.0405, B 0.00082626, combined 1.0207. Independent verifier v5 PASS 6/6 full evaluation replay including closed-loop block decisions max diff 0.** New learning attempts **15** (5 arms ×3 fresh seeds); cumulative ledger **2,935** under user-authorized no-fixed-cap phase.

Fresh data seed `2026132100`, model seeds `2026132101–2103`. Two tasks (order_easy A, static B); Phase1 A 3,000 updates then Phase2 B 2,500 as 10 blocks ×250; at each block start TaskB validation mean decides the block's replay count (0 until the 0.01 gate passes, then r_high). Plain core width14/horizon6 (308 params), Adam lr0.001, batch32, clip1, gate .01, CPU single thread/run9 workers. Arms NO_REPLAY, REPLAY_R1, GATE_R1, GATE_R4, GATE_R8. 15 runs all `ok`.

## Results (medians over 3 seeds)

| Arm | A pass | B pass | A mean | B mean | Combined | Replay-on fraction | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|
| NO_REPLAY | 0/3 | 3/3 | 2.0405 | 0.00082626 | 1.0207 | 0.00 | 14.9 |
| REPLAY_R1 (reference) | 1/3 | 3/3 | 0.004569 | 0.0020368 | 0.0033029 | 1.00 | 22.7 |
| GATE_R1 | **2/3** | 3/3 | 0.0043438 | 0.0018533 | **0.0030985** | 0.63 | 19.9 |
| GATE_R4 | 2/3 | 3/3 | **0.0039813** | 0.004582 | 0.0041581 | 0.53 | 32.2 |
| GATE_R8 | 1/3 | 2/3 | 0.029656 | 0.002957 | 0.016307 | 0.43 | 36.5 |

- **Frozen criteria vs REPLAY_R1** (retention: A median< and pass≥; acquisition: B median≤ and pass≥; composite: both-pass≥ and combined<; all required): only `GATE_R1` meets all three → `H06RG_GATE_R1_SUPPORTED`; `GATE_R4` fails acquisition/composite; `GATE_R8` fails all. `any_supported` true → overall SUPPORTED.
- **Interpretation:** delaying replay until the new task's gate is reached, then replaying at ratio 1, improves the A/B tradeoff over uniform replay in this proxy (better A with equal-or-better B), while heavier post-gate replay (4/8) over-corrects and hurts B. The mechanism is a simple closed-loop schedule, not a new module; the gain is modest (one extra A seed) and 3-seed median-based. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.
- **Next hypotheses:** gate-triggered replay on the three-task protocol; hysteresis/threshold tuning of the trigger; per-task schedule with B-loss floor; combination with sync (which has no stable benefit so far).

## Verification and limits

Independent verifier `h06rg_verify_v5.py`: **PASS 6/6**. Pre-run manifest10 text hashes+dataset SHA256 `f0a649b63dcee56a41c7547ca505569f67fc6a576f0555d25ccbab6b4abe538a`; archive31 files / 413,056 bytes full hashes (data1, records15, checkpoints15); 15-run grid all `ok`; full evaluation replay including the closed-loop per-block replay decisions matches state dicts, metrics, replay_counts and diagnostics max diff0; summary, gate criteria, verdicts and ledger(15 new, prior2920, cumulative2935) recomputed. Preserved failures: `attempt1_verify_error.txt` (path constants still v25; v2 fixed only paths), `attempt2_verify_error.txt` (dataset filename; v3), `attempt3_verify_error.txt` (v25 criteria block; v4), `attempt4_verify_error.txt` (run-count and ledger literals; v5). Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 308 params, 5,500 updates per run, 5 arms×3 fresh seeds, 9 parallel CPU workers, probe-state MDP; gate evaluated at block starts only; verifier replays evaluation episodes and closed-loop decisions; stored-data replay assumed free; single-neuron ablation/boundary and one-point gradient diagnostics only; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
