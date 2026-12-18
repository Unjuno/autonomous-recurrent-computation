# H06/R05/R12 gate-triggered replay v2 (three-task retention) — result report

Date: 2026-12-19 (Asia/Tokyo). Prereg: `../preregistration/H06_GATE_TRIGGERED_REPLAY_V2.md`; experiment: `../experiments/h06_gate_triggered_replay_v2/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_GATE_TRIGGERED_REPLAY_V2_NOT_SUPPORTED`** (`H06_GATE2_NONE_SUPPORTED`). The v26 two-task gate-triggered replay win did not extend to three tasks: strict-01, loose-02 and hysteresis gate arms all failed the frozen retention criterion vs fixed replay (TaskA medians 0.0021276–0.0026074 vs 0.0020676 with 2/3 vs 3/3 passes), though they improved TaskB and combined medians (GATE_T002 combined 0.28333, B 0.84711 vs 0.41421/1.24). TaskB was never retained by any arm (0/3, .85–1.24) and all-three pass was 0 everywhere. Independent verifier PASS6/6 full replay including closed-loop decisions max diff0; new attempts12; cumulative ledger2,947.

Fresh data seed2026132200, model seeds2026132201–2203. Three quadratic tasks A→B→C, Phase1 A 2,000 plain then B, C at 10 blocks×200 each. At each block the current task's validation mean sets replay 0/1: fixed always-on, gate .01, gate .02, hysteresis .01 latched. Replay round-robin over old tasks, gradient averaged. Plain torch core width14/horizon6 (196-param W; kernel metrics with c=0), lr.001, batch32, clip1, gate.01, CPU single thread/run9 workers.12 runs all ok.

## Results (medians over3 seeds)

| Arm | A pass | A mean | B pass | B mean | C pass | C mean | All-3 | Combined | Replay-on frac | cosAB | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| REPLAY_FIXED (reference) | 3/3 | **0.0020676** | 0/3 | 1.24 | 3/3 | 0.002256 | 0 | 0.41421 | 1.00 | 0.276 | 26.6 |
| GATE_T001 | 2/3 | 0.0026074 | 0/3 | 1.0237 | 3/3 | 0.0023032 | 0 | 0.3425 | 0.48 | 0.434 | 21.8 |
| GATE_T002 | 2/3 | 0.002287 | 0/3 | **0.84711** | 2/3 | **0.0015** | 0 | **0.28333** | 0.67 | 0.432 | 22.9 |
| GATE_HYST | 2/3 | 0.0021276 | 0/3 | 1.1458 | 2/3 | 0.0018282 | 0 | 0.38292 | 0.68 | 0.454 | 23.1 |

- Criteria vs REPLAY_FIXED: old-task retention false for all gate arms (A worse, 2<3 passes); acquisition preserved for T001 (C) but not T002/HYST; composite improved for all; no arm all three → all NOT_SUPPORTED; any_supported false → overall NOT_SUPPORTED.
- **Interpretation:** on three tasks the intermediate task B is never retained by any schedule (0/3), so retention is dominated by an unkeepable task; gate-triggered replay shifts quality toward B/C and lowers combined error but does not satisfy the preregistered retention criterion. The v26 two-task positive is protocol-specific. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.
- **Next hypotheses:** protect/acquire alternation, per-task replay ratios, B-loss-floor schedule, longer per-task budgets.

## Verification and artifacts

- Independent verifier `src/h06g3_verify.py`: **PASS 6/6** (`experiments/h06_gate_triggered_replay_v2/verification.json`):10 pre-run text hashes + dataset SHA256 `f6a416f4be60c327672340091d9b32fe663b20444a73f22ef564c5efd4197fb2`; archive25 files/538,261 bytes full hashes;12-run grid all ok; full replay incl closed-loop decisions matches replay counts, traces, checkpoints, metrics, combined, all-three and diagnostics max diff0; summary, criteria, verdicts and ledger(12 new,prior2935,cumulative2947) recomputed.
- Code: `src/h06g3_freeze.py`, `src/h06g3_runner.py`, `src/h06g3_archive_manifest.py`, `src/h06g3_verify.py`, reused frozen `src/h16_sync_model.py`/`src/model_kernel_v1.py`; config `configs/h06_gate_triggered_replay_v2.json`; prereg `preregistration/H06_GATE_TRIGGERED_REPLAY_V2.md`; experiment `experiments/h06_gate_triggered_replay_v2/`; external archive `~/ARC_Library/ARC_AOS_h06_gate_triggered_replay_v2`.
- Limits: synthetic shared-basis three-task quadratic proxy, plain torch core width14 horizon6 196-param W (kernel metrics with c=0), Phase1 2,000 + 2×10 blocks×200 =6,000 updates, 4 arms×3 fresh seeds, 9 parallel CPU workers, probe-state MDP; gate evaluated at block starts only; verifier replays evaluation episodes and closed-loop decisions; stored-data replay assumed free; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
