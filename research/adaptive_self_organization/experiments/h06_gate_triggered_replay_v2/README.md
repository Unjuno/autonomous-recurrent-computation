# H06/R05/R12 gate-triggered replay v2 (three-task retention)

Status: **COMPLETE — overall `H06_GATE_TRIGGERED_REPLAY_V2_NOT_SUPPORTED` (`H06_GATE2_NONE_SUPPORTED`). The two-task gate-triggered win (v26) did not extend to the three-task A→B→C protocol: no gate arm (strict .01, loose .02, hysteresis) met all frozen criteria vs fixed replay. Gate arms improved median TaskB and combined error (GATE_T002 combined .28333 vs REPLAY_FIXED .41421; B .84711 vs 1.24) but failed the retention criterion because TaskA medians were not lower (GATE_T001 .0026074, T002 .002287, HYST .0021276 vs reference .0020676; A pass 2/3 vs 3/3). TaskB was never retained by any arm (0/3 pass, medians .85–1.24) and all-three pass was 0 everywhere. Independent verifier PASS 6/6 full training replay including closed-loop block decisions max diff 0.** New learning attempts **12** (4 arms ×3 fresh seeds); cumulative ledger **2,947** under user-authorized no-fixed-cap phase.

Fresh data seed `2026132200`, model seeds `2026132201–2203`. Three quadratic tasks A→B→C, Phase1 A 2,000 plain then B and C at 10 blocks ×200 each. At each block the current task's validation mean decides replay (0/1): fixed always-on; gate .01; gate .02; hysteresis at .01 latched per phase. Replay draws round-robin over old tasks and averages gradients. Plain torch core width14/horizon6 (196-param W; kernel metrics with c=0), Adam lr0.001, batch32, clip1, gate .01, CPU single thread/run9 workers. 12 runs all `ok`.

## Results (medians over 3 seeds)

| Arm | A pass | A mean | B pass | B mean | C pass | C mean | All-3 pass | Combined | Replay-on fraction | cosAB | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| REPLAY_FIXED (reference) | 3/3 | **0.0020676** | 0/3 | 1.24 | 3/3 | 0.002256 | 0 | 0.41421 | 1.00 | 0.276 | 26.6 |
| GATE_T001 | 2/3 | 0.0026074 | 0/3 | 1.0237 | 3/3 | 0.0023032 | 0 | 0.3425 | 0.48 | 0.434 | 21.8 |
| GATE_T002 | 2/3 | 0.002287 | 0/3 | **0.84711** | 2/3 | **0.0015** | 0 | **0.28333** | 0.67 | 0.432 | 22.9 |
| GATE_HYST | 2/3 | 0.0021276 | 0/3 | 1.1458 | 2/3 | 0.0018282 | 0 | 0.38292 | 0.68 | 0.454 | 23.1 |

- **Frozen criteria vs REPLAY_FIXED** (old tasks: A and B medians< with pass≥; acquisition: C median≤ with pass≥; composite: all-three pass≥ and combined<; all required): none of the gate arms meets old-task retention (A medians above reference with 2<3 passes); composite improves for all three but that is not sufficient. Verdicts `H06G3_GATE_*_NOT_SUPPORTED`; `any_supported` false → overall NOT_SUPPORTED.
- **Interpretation:** on three tasks the old intermediate task B is never retained by any arm (0/3, ~0.85–1.24), so retention is dominated by a task the circuit cannot keep under any schedule; gate-triggered replay trades some A quality for better B/C and lower combined error but does not satisfy the preregistered retention criterion. The v26 two-task positive is therefore protocol-specific. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.
- **Next hypotheses:** gate-triggered replay with an explicit A-protection phase (alternate protect/acquire), per-task replay ratios, B-loss-floor schedule, and longer per-task budgets.

## Verification and limits

Independent verifier `h06g3_verify.py`: **PASS 6/6**. Pre-run manifest10 text hashes+dataset SHA256 `f6a416f4be60c327672340091d9b32fe663b20444a73f22ef564c5efd4197fb2`; archive25 files / 538,261 bytes full hashes (data1, records12, checkpoints12); 12-run grid all `ok`; verifier replays Phase1 plus both block stages with the closed-loop replay decisions from the same RNG, matches replay counts, probe traces, checkpoints, final metrics, combined error, all-three flag and diagnostics max diff0; summary, criteria, verdicts and ledger(12 new, prior2935, cumulative2947) recomputed. Limits: synthetic shared-basis three-task quadratic proxy, plain torch core width14 horizon6 196-param W (kernel metrics with c=0), Phase1 2,000 + 2×10 blocks×200 =6,000 updates, 4 arms×3 fresh seeds, 9 parallel CPU workers, probe-state MDP; gate evaluated at block starts only; verifier replays evaluation episodes and closed-loop decisions; stored-data replay assumed free; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
