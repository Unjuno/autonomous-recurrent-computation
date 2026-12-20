# H06/R05/R12 width x learning-rate sweep under 2:1 replay v1 — result report

Date: 2026-12-20 (Asia/Tokyo). Prereg: `../preregistration/H06_WIDTH_LR_REPLAY_V1.md`; experiment: `../experiments/h06_width_lr_replay_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** **`H06_WIDTH_LR_REPLAY_V1_SUPPORTED`** (tuning improves over the committed reference). Best arm `W28_LR003` with all three task gates passing on all three seeds. Artifact/analysis verifier PASS 7/7; new attempts 18; cumulative ledger 3,451.

Fresh data seed `2026135200`, model seeds `2026135201..5203`; split train2048/probe512/val512/test2048; shared basis `b=[.5u^2,.5v^2,.5uv]` with TaskA/B/C mixers; `CoupledActivationARC` GELU, horizon6, read steps `[2,4,6]`, fixed readout, dense W, task-channel input; Adam batch32 clip1, gate all3 outputs<=.01 per task; CUDA. Phase1 A 2,000 updates; stages B/C 10 blocks x 200 updates with fixed 2:1 replay `[2,1]`. 18 runs all ok.

## Results (medians over 3 seeds)

| Arm | Width | lr | Pass A/B/C | All-3 | Combined |
|---|---:|---:|---|---:|---:|
| **W28_LR003** | 28 | .003 | 3/3/3 | **3/3** | **0.0014239** |
| W28_LR010 | 28 | .01 | 3/2/2 | 2/3 | 0.0036193 |
| W56_LR003 (ref) | 56 | .003 | 3/2/2 | 1/3 | 0.0023559 |
| W56_LR010 | 56 | .01 | 1/1/1 | 1/3 | 0.030777 |
| W112_LR003 | 112 | .003 | 0/0/0 | 0/3 | 0.012256 |
| W112_LR010 | 112 | .01 | 1/1/1 | 1/3 | 0.672591 |

- **Criteria:** best arm (lowest median combined) = W28_LR003; improves over reference W56_LR003 (.00142387 < .00235587) with all-three 3 >= 1 -> SUPPORTED. `best_width_is_56 = false`, `best_lr_is_0003 = true`.
- **Scaling reading:** width effects are non-monotone and lr-dependent; at lr .003 W28 < W56 < W112, and width 112 passes no task gate at lr .003. Not a universal optimum claim: one protocol/dataset/activation, 3 seeds.
- **Pre-run corrections:** manifest filename and dataset-path literal fixed before the first run; regenerated dataset byte-identical (`6df0a246...a58a`); `prerun_freeze_corrections.txt`.

## Verification and artifacts

- Artifact/analysis verifier `src/h06wl_verify.py`: **PASS 7/7** (`experiments/h06_width_lr_replay_v1/verification.json`): 9 pre-run text hashes + dataset SHA256 `6df0a246692c81c6ab97a0289c728dd38edb722154f70787be0999343d51a58a`; archive 37 files / 955,143 bytes full hashes; 18-run grid; summary, criteria, verdicts and ledger (18 new, prior 3,433, cumulative 3,451) recomputed. GPU training replay is not bitwise reproducible; verification is artifact/analysis based.
- Code: `src/h06wl_freeze.py`, `src/h06wl_runner.py`, `src/h06wl_archive_manifest.py`, `src/h06wl_verify.py`, reused frozen `src/h06_act_model.py`, `src/h10_arc_jepa_v2_model.py`; config `configs/h06_width_lr_replay_v1.json`; prereg `preregistration/H06_WIDTH_LR_REPLAY_V1.md`; experiment `experiments/h06_width_lr_replay_v1/`; external archive `~/ARC_Library/ARC_AOS_h06_width_lr_replay_v1`.
- Limits: synthetic three-task quadratic proxy, GELU coupled ARC core, widths 28/56/112 x lr .003/.01, 6,000 updates, 3 fresh seeds, CUDA; no circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological or broad H06/R05/R12/final-target claim. All broad H/R claims remain NOT_VERIFIED.
