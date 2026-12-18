# H06/R05/R12 replay-buffer capacity and task-weighted ratio v1

Status: **COMPLETE — overall `H06_REPLAY_CAPACITY_V1_NOT_SUPPORTED` (`H06_BUFFER_CAPACITY_NO_EFFECT`, `H06_BUFFER_CAPACITY_NOT_MONOTONE`, `H06_B_WEIGHTED_NOT_BETTER`). Replay from even a 64-sample TaskA buffer already restored the TaskA gate (3/3 pass, median 0.0034285 vs 2.8552 without replay) and larger buffers of 256/1024/2048 did not meaningfully improve it (0.0016269/0.0018271/0.0014136; non-monotone). Every replay arm paid a TaskB cost (medians 0.0020–0.0027 vs 0.0015361 without replay), so under the frozen criteria (retention improved AND acquisition preserved AND composite) no arm was supported; the B-weighted 1:2 arm was not better than buffer-2048. Buffer capacity therefore has little effect beyond a tiny buffer in this proxy; the A/B tradeoff, not buffer size, is the binding constraint. Independent verifier v3 PASS 6/6 full evaluation replay max diff 0.** New learning attempts **18** (6 arms ×3 fresh seeds); cumulative ledger **2,920** under user-authorized no-fixed-cap phase.

Fresh data seed `2026132000`, model seeds `2026132001–2003`. Two tasks (order_easy A, static B), Phase1 A 3,000 updates then Phase2 B 2,500 (10 blocks ×250); replay draws one A minibatch per update from the first N samples of the A train set (buffer N), or uses weighted loss `(1/3)A+(2/3)B` for B_WEIGHTED. Plain ARC core width14/horizon6 (308 params), Adam lr0.001, batch32, clip1, gate .01, CPU single thread/run9 workers. 18 runs all `ok`.

## Results (medians over 3 seeds)

| Arm | A pass | B pass | A mean | B mean | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|
| NO_REPLAY | 0/3 | 3/3 | 2.8552 | **0.0015361** | 1.4281 | 15.3 |
| BUFFER_64 | 3/3 | 3/3 | 0.0034285 | 0.0020178 | 0.0027771 | 22.7 |
| BUFFER_256 | 3/3 | 3/3 | 0.0016269 | 0.0026186 | 0.0021228 | 22.5 |
| BUFFER_1024 | 3/3 | 3/3 | 0.0018271 | 0.0022979 | 0.0020625 | 22.6 |
| BUFFER_2048 | 3/3 | 2/3 | 0.0014136 | 0.0026763 | 0.0021327 | 22.6 |
| B_WEIGHTED | 3/3 | 3/3 | 0.0020619 | 0.0023494 | 0.0021938 | 21.4 |

- **Frozen criteria vs NO_REPLAY** (retention: A median< and pass≥; acquisition: B median≤ and pass≥; composite: both-pass≥ and combined<): retention true for all replay arms, acquisition FALSE for all (B medians above no-replay), composite true → `arm_supported` false everywhere → `H06RP_*_NOT_SUPPORTED`.
- **Buffer tests:** `buffer_monotone` false (A not monotone across 64→2048); `capacity_matters` false (BUFFER_2048 not supported and its combined 0.0021327 not lower than BUFFER_64 0.0027771 by the frozen rule's support condition); `b_weighted_better` false (0.0021938 > 0.0021327). Overall `H06_REPLAY_CAPACITY_V1_NOT_SUPPORTED`.
- **Interpretation:** a tiny 64-sample buffer suffices to protect the old task; buffer capacity beyond that is not the bottleneck, and the persistent TaskB cost (replay dilutes acquisition) blocks the frozen criteria. This is consistent with v12's replay-ratio tradeoff (best combined at ratio 1). Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.

Provenance note: the frozen v25 manifest lists the v12 prereg path in its text_files (inherited uppercase filename); the actual v25 prereg is `preregistration/H06_REPLAY_CAPACITY_V1.md` (committed). Frozen files unchanged.

## Verification and limits

Independent verifier `h06rp_verify_v3.py`: **PASS 6/6**. Pre-run manifest10 text hashes+dataset SHA256 `f81b109772d71607677d8efce6d87a254e06f4a70bd5e7b8345b26c38cd5d40c`; archive37 files / 430,565 bytes full hashes (data1, records18, checkpoints18); 18-run grid all `ok`; verifier replays Phase1 plus Phase2 blocks with recorded replay actions and buffer sampling from the same RNG, matches checkpoints/metrics/diagnostics max diff0; summary, buffer tests, verdicts and ledger(18 new, prior2902, cumulative2920) recomputed. Preserved failures: `attempt1_runner_error.txt` (`active_times` key; v2/v2-verify constant (1,3,5)), `attempt2_verify_error.txt` (`len(runs)==15`; v3 fixed only that literal). Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 308 params, Phase1 3,000 + Phase2 10 blocks×250 =5,500 updates, buffer sizes 64/256/1024/2048 at fixed replay ratio 1 plus one B-weighted arm, 6 arms×3 fresh seeds, 9 parallel CPU workers, probe-state MDP; verifier replays evaluation episodes and diagnostics only, not meta-training trajectories; stored-data replay assumed free; single-neuron ablation/boundary and one-point gradient diagnostics only; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
