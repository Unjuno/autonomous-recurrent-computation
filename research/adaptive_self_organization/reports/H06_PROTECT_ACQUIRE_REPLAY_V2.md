# H06/R05/R12 protect/acquire replay v2 (longer budgets, A floor) — result report

Date: 2026-12-19 (Asia/Tokyo). Prereg: `../preregistration/H06_PROTECT_ACQUIRE_REPLAY_V2.md`; experiment: `../experiments/h06_protect_acquire_replay_v2/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_PROTECT_ACQUIRE_REPLAY_V2_NOT_SUPPORTED`** (`H06_PA2_NONE_SUPPORTED`). Doubling per-task budgets to 4,000 did not let intermediate TaskB reach its gate (0/3 in every arm, medians .77–1.81), and closed loops (gate .01, floor, A-floor) again lowered TaskB and combined medians (best .25596 vs .60322) but not TaskA by the frozen criterion (best closed A .00075197 vs reference .00055771, both 3/3; A-floor .0079972 1/3). All-three pass 0. Independent verifier PASS6/6 full replay incl closed-loop decisions max diff0; new attempts12; cumulative ledger2,987.

Fresh data seed2026132500, model seeds2026132501–2503. Three quadratic tasks A→B→C, Phase1 A 4,000 plain then B, C at 20 blocks×200 each (12,000 updates). Block replay 0/1 over old tasks: fixed always; gate .01; floor (enter ≤.01, leave >.02); A-floor (replay A while TaskA val > .01). Plain core width14/horizon6 (196-param W; kernel metrics c=0), lr.001, batch32, clip1, gate .01, CPU single thread/run9 workers. 12 runs all ok.

## Results (medians over3 seeds)

| Arm | A pass | A mean | B pass | B mean | C pass | C mean | All-3 | Combined | Replay-on fraction | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| REPLAY_FIXED (reference) | 3/3 | **0.00055771** | 0/3 | 1.8086 | 3/3 | **0.00053829** | 0 | 0.60322 | 1.00 | 53.9 |
| GATE_T001 | 3/3 | 0.00078904 | 0/3 | 0.76722 | 3/3 | 0.00076455 | 0 | **0.25596** | 0.82 | 49.9 |
| FLOOR_REPLAY | 3/3 | 0.00075197 | 0/3 | 0.77871 | 3/3 | 0.00070026 | 0 | 0.2598 | 0.86 | 49.5 |
| FLOOR_A_REPLAY | 1/3 | 0.0079972 | 0/3 | 1.0189 | 3/3 | 0.00025328 | 0 | 0.34688 | 0.53 | 43.6 |

- Criteria vs REPLAY_FIXED: old-task retention false for all closed loops (A medians higher); all NOT_SUPPORTED; any_supported false → NOT_SUPPORTED.
- **Interpretation:** the intermediate task B is simply not learnable to gate with this 14-wide core even at 4,000 updates, so the "gate" premise remains unmet; the A-replay floor did not protect A better (worst A, best C). Longer budgets and floor variants do not recover retention. The mechanism remains two-task-specific. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h06g5_verify.py`: **PASS 6/6** (`experiments/h06_protect_acquire_replay_v2/verification.json`):10 pre-run text hashes + dataset SHA256 `14a12666cc9fd4b4fa50c6f67d7c50e2fcd417ad9f2985d8178a9ebec17954c4`; archive25 files/582,600 bytes full hashes;12-run grid all ok; full replay incl closed-loop decisions matches first B-gate block, replay counts, traces, checkpoints, metrics, combined, all-three and diagnostics max diff0; summary, criteria, verdicts and ledger(12 new,prior2975,cumulative2987) recomputed.
- Code: `src/h06g5_freeze.py`, `src/h06g5_runner.py`, `src/h06g5_runner_v2.py`, `src/h06g5_archive_manifest.py`, `src/h06g5_verify.py`, reused frozen `src/h16_sync_model.py`/`src/model_kernel_v1.py`; config `configs/h06_protect_acquire_replay_v2.json`; prereg `preregistration/H06_PROTECT_ACQUIRE_REPLAY_V2.md`; experiment `experiments/h06_protect_acquire_replay_v2/`; external archive `~/ARC_Library/ARC_AOS_h06_protect_acquire_replay_v2`.
- Limits: synthetic shared-basis three-task quadratic proxy, plain torch core width14 horizon6 196-param W, Phase1 4,000 + 2×20 blocks×200 =12,000 updates, 4 arms×3 fresh seeds, 9 parallel CPU workers, probe-state MDP; gate/floor evaluated at block starts only; verifier replays evaluation episodes and closed-loop decisions; stored-data replay assumed free; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
