# H06/R05/R12 joint multi-task upper bound vs sequential v1 (P1 test) — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H06_JOINT_UPPER_BOUND_V1.md`; experiment: `../experiments/h06_joint_upper_bound_v1/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_JOINT_UPPER_BOUND_V1_NOT_SUPPORTED`** for P1's strict-gate prediction, with **`H06_JOINT_ALIGNMENT_INCREASED`** supporting P1's alignment component descriptively. Joint balanced training cut median combined test error ~160× (0.0096746 vs 1.57352) and flipped final gradient cosine from −0.159 to +0.288, but both-task gate pass count stayed 0. Independent verifier PASS6/6 full training replay max diff0; new attempts15; cumulative ledger2,666.

Fresh data seed2026130300, model seeds2026130301–0303. Tasks: order_easy A (time-dependent) + static quadratic B on the plain 196-param ARC-style torch core width14/horizon6; Phase1 3,000 updates (evaluate A), Phase2 2,500; gate all3 outputs≤.01 per task; CPU single thread/run6 workers. Arms: SEQUENTIAL, SEQUENTIAL_REPLAY (Phase2 0.5B+0.5A), JOINT_BALANCED, JOINT_A_WEIGHTED (2/3 A), JOINT_ALTERNATE (500-block alternation).15 runs all ok.

## Results (medians over3 seeds)

| Arm | P1-end A pass | Final A pass | A mean | Final B pass | B mean | Combined | cosAB | min angle | proj B on UA4 | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SEQUENTIAL | 3/3 | 0/3 | 3.14199 | 3/3 | 0.00185988 | 1.57352 | −0.159 | 52.7° | 0.848 | 59.38 |
| SEQUENTIAL_REPLAY | 3/3 | 0/3 | 0.0233667 | 0/3 | 0.0221683 | 0.0296788 | −0.020 | 78.3° | 0.760 | 81.97 |
| JOINT_BALANCED | 0/3 | 0/3 | 0.0137521 | 1/3 | 0.00559719 | **0.0096746** | **+0.288** | 79.6° | 0.718 | 105.81 |
| JOINT_A_WEIGHTED | 0/3 | 0/3 | **0.00734016** | 0/3 | 0.0134715 | 0.0104058 | +0.290 | 87.7° | 0.801 | 106.19 |
| JOINT_ALTERNATE | 0/3 | 1/3 | 0.00659753 | 0/3 | 2.31289 | 1.15974 | +0.060 | 71.4° | 0.801 | 58.47 |

- P1 criteria (both-pass count > SEQUENTIAL AND combined <): first fails for all (0 vs 0), second holds for all → NOT_SUPPORTED. Alignment increased: JOINT_BALANCED +.288 > SEQUENTIAL −.159.
- **Interpretation:** joint training reaches an aligned shared solution and far lower combined error (consistent with shared-solution/subspace-competition theory), but within 5,000 updates does not satisfy the strict gate on both tasks; TaskA gating at the Phase1 checkpoint drops to 0/3 under joint because early A updates are diluted. Sequential keeps B but loses A; joint/replay keep A better but lose B. No arm gets both gates. Next: longer joint budget, per-task loss normalization, gate-aware stopping, and replay-ratio sweeps.
- Per-task sample counts differ between arms (recorded: joint 5500/5500, replay 5500/2500, sequential 3000/2500, alternate 3000/2500). Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h06ju_verify.py`: **PASS 6/6** (`experiments/h06_joint_upper_bound_v1/verification.json`):10 pre-run text hashes + dataset SHA256 `7aa9db2fe4a9ec2116ec080aea4374856b5e906391a6a3501d99f04c3b2707f1`; archive31 files/385,514 bytes full hashes;15-run grid all ok; full 5,000-update replay all15 matches state dicts, Phase1 metrics, task update counts, final metrics and diagnostics max diff0; summary, criteria, verdicts and ledger(15 new,prior2651,cumulative2666) recomputed.
- Code: `src/h06ju_freeze.py`, `src/h06ju_runner.py`, `src/h06ju_archive_manifest.py`, `src/h06ju_verify.py`, reused frozen `src/h16_sync_model.py` (plain core) and `src/h10_arc_jepa_v2_model.py` (phi); config `configs/h06_joint_upper_bound_v1.json`; prereg `preregistration/H06_JOINT_UPPER_BOUND_V1.md`; experiment `experiments/h06_joint_upper_bound_v1/`; external archive `~/ARC_Library/ARC_AOS_h06_joint_upper_bound_v1`.
- Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 196 params, 5,000 optimizer updates, 5 arms×3 fresh seeds, 6 parallel CPU workers; joint arms use both-task updates per optimizer step (per-task sample counts recorded, not equalized); single-neuron ablation/boundary and one-point gradient diagnostics only; verifier replays full training trajectories; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
