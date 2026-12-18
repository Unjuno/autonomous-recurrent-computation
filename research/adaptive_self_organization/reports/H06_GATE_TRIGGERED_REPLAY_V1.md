# H06/R05/R12 gate-triggered replay intensification v1 — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H06_GATE_TRIGGERED_REPLAY_V1.md`; experiment: `../experiments/h06_gate_triggered_replay_v1/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_GATE_TRIGGERED_REPLAY_V1_SUPPORTED`** (`H06_GATE_ANY_SUPPORTED`): `GATE_R1` met all three frozen criteria vs fixed `REPLAY_R1` (A 0.0043438 with 2/3 pass vs 0.004569 1/3; B 0.0018533 vs 0.0020368, 3/3 both; combined 0.0030985 vs 0.0033029) with replay active in 63% of blocks. `GATE_R4`/`GATE_R8` were NOT_SUPPORTED. Independent verifier v5 PASS6/6 full evaluation replay incl closed-loop decisions max diff0; new attempts15; cumulative ledger2,935.

Fresh data seed2026132100, model seeds2026132101–2103. Two tasks (order_easy A, static B); Phase1 A 3,000 + Phase2 B 2,500 (10 blocks×250). At each block start TaskB validation mean sets the block's replay count: 0 until the .01 gate passes, then r_high. Plain core width14/horizon6 (308 params), lr.001, batch32, clip1, gate.01, CPU single thread/run9 workers. Arms NO_REPLAY, REPLAY_R1, GATE_R1, GATE_R4, GATE_R8.15 runs all ok.

## Results (medians over3 seeds)

| Arm | A pass | B pass | A mean | B mean | Combined | Replay-on fraction | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|
| NO_REPLAY | 0/3 | 3/3 | 2.0405 | 0.00082626 | 1.0207 | 0.00 | 14.9 |
| REPLAY_R1 (reference) | 1/3 | 3/3 | 0.004569 | 0.0020368 | 0.0033029 | 1.00 | 22.7 |
| GATE_R1 | **2/3** | 3/3 | 0.0043438 | 0.0018533 | **0.0030985** | 0.63 | 19.9 |
| GATE_R4 | 2/3 | 3/3 | **0.0039813** | 0.004582 | 0.0041581 | 0.53 | 32.2 |
| GATE_R8 | 1/3 | 2/3 | 0.029656 | 0.002957 | 0.016307 | 0.43 | 36.5 |

- Criteria vs REPLAY_R1: GATE_R1 retention+acquisition+composite all true → supported; GATE_R4 acquisition/composite false; GATE_R8 all false. Any supported → overall supported.
- **Interpretation:** deferring replay until TaskB gates, then replaying at ratio1, improves the A/B tradeoff over uniform replay (better A, equal-or-better B); heavier post-gate replay over-corrects and hurts B. A simple closed-loop schedule, modest gain (one extra A seed), 3-seed medians. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h06rg_verify_v5.py`: **PASS 6/6** (`experiments/h06_gate_triggered_replay_v1/verification.json`):10 pre-run text hashes + dataset SHA256 `f0a649b63dcee56a41c7547ca505569f67fc6a576f0555d25ccbab6b4abe538a`; archive31 files/413,056 bytes full hashes;15-run grid all ok; full replay incl closed-loop decisions matches state dicts/metrics/replay_counts/diagnostics max diff0; summary, criteria, verdicts and ledger(15 new,prior2920,cumulative2935) recomputed.
- Code: `src/h06rg_freeze.py`, `src/h06rg_runner.py`, `src/h06rg_archive_manifest.py`, `src/h06rg_verify.py`..`_v5.py`, reused frozen `src/h16_sync_model.py`; config `configs/h06_gate_triggered_replay_v1.json`; prereg `preregistration/H06_GATE_TRIGGERED_REPLAY_V1.md`; experiment `experiments/h06_gate_triggered_replay_v1/`; external archive `~/ARC_Library/ARC_AOS_h06_gate_triggered_replay_v1`.
- Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 308 params, 5,500 updates per run, 5 arms×3 fresh seeds, 9 parallel CPU workers, probe-state MDP; gate evaluated at block starts only; verifier replays evaluation episodes and closed-loop decisions; stored-data replay assumed free; single-neuron ablation/boundary and one-point gradient diagnostics only; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
