# H06/R05/R12 replay-buffer capacity and task-weighted ratio v1 — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H06_REPLAY_CAPACITY_V1.md`; experiment: `../experiments/h06_replay_capacity_v1/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_REPLAY_CAPACITY_V1_NOT_SUPPORTED`**; **`H06_BUFFER_CAPACITY_NO_EFFECT`**, **`H06_BUFFER_CAPACITY_NOT_MONOTONE`**, **`H06_B_WEIGHTED_NOT_BETTER`**. A 64-sample replay buffer already restores the TaskA gate (3/3, median 0.0034285 vs 2.8552) and larger buffers do not clearly help (0.0016–0.0018 non-monotone); every replay arm pays a TaskB cost (0.0020–0.0027 vs 0.0015361), so no arm meets the frozen acquisition criterion. Independent verifier v3 PASS6/6 full evaluation replay max diff0; new attempts18; cumulative ledger2,920.

Fresh data seed2026132000, model seeds2026132001–2003. Two tasks (order_easy A, static B), Phase1 A3,000 + Phase2 B2,500 (10 blocks×250); replay 1 A minibatch per update from the first N samples (N=64/256/1024/2048) or B-weighted `(1/3)A+(2/3)B`. Plain core width14/horizon6 308 params, lr.001, batch32, clip1, gate.01, CPU single thread/run9 workers.18 runs all ok.

## Results (medians over3 seeds)

| Arm | A pass | B pass | A mean | B mean | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|
| NO_REPLAY | 0/3 | 3/3 | 2.8552 | **0.0015361** | 1.4281 | 15.3 |
| BUFFER_64 | 3/3 | 3/3 | 0.0034285 | 0.0020178 | 0.0027771 | 22.7 |
| BUFFER_256 | 3/3 | 3/3 | 0.0016269 | 0.0026186 | 0.0021228 | 22.5 |
| BUFFER_1024 | 3/3 | 3/3 | 0.0018271 | 0.0022979 | 0.0020625 | 22.6 |
| BUFFER_2048 | 3/3 | 2/3 | 0.0014136 | 0.0026763 | 0.0021327 | 22.6 |
| B_WEIGHTED | 3/3 | 3/3 | 0.0020619 | 0.0023494 | 0.0021938 | 21.4 |

- Criteria vs NO_REPLAY: retention true all replay arms, acquisition false all (B worse than no-replay median), composite true → no arm supported.
- Buffer tests: monotone false; capacity effect false (2048 combined not lower than 64 by the frozen support rule); B-weighted not better. Overall NOT_SUPPORTED.
- **Interpretation:** a tiny buffer suffices for old-task protection; buffer capacity is not the bottleneck, while the A/B tradeoff is (consistent with v12). Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.
- **Preserved failures:** `active_times` key (v2/v2-verify constant (1,3,5)); `len(runs)==15` literal (v3).

## Verification and artifacts

- Independent verifier `src/h06rp_verify_v3.py`: **PASS 6/6** (`experiments/h06_replay_capacity_v1/verification.json`):10 pre-run text hashes + dataset SHA256 `f81b109772d71607677d8efce6d87a254e06f4a70bd5e7b8345b26c38cd5d40c`; archive37 files/430,565 bytes full hashes;18-run grid all ok; full replay matches checkpoints/metrics/diagnostics max diff0; summary, buffer tests, verdicts and ledger(18 new,prior2902,cumulative2920) recomputed.
- Code: `src/h06rp_freeze.py`, `src/h06rp_runner.py`, `src/h06rp_runner_v2.py`, `src/h06rp_runner_v3.py`, `src/h06rp_archive_manifest.py`, `src/h06rp_verify.py`, `src/h06rp_verify_v2.py`, `src/h06rp_verify_v3.py`, reused frozen `src/h16_sync_model.py`; config `configs/h06_replay_capacity_v1.json`; prereg `preregistration/H06_REPLAY_CAPACITY_V1.md`; experiment `experiments/h06_replay_capacity_v1/`; external archive `~/ARC_Library/ARC_AOS_h06_replay_capacity_v1`.
- Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 308 params, Phase1 3,000 + Phase2 10 blocks×250 =5,500 updates, buffer sizes 64/256/1024/2048 at fixed replay ratio 1 plus one B-weighted arm, 6 arms×3 fresh seeds, 9 parallel CPU workers, probe-state MDP; verifier replays evaluation episodes and diagnostics only, not meta-training trajectories; stored-data replay assumed free; single-neuron ablation/boundary and one-point gradient diagnostics only; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
