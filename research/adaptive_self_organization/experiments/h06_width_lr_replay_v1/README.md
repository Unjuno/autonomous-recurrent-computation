# H06/R05/R12 width x learning-rate sweep under the 2:1 replay protocol v1

Status: **COMPLETE — overall `H06_WIDTH_LR_REPLAY_V1_SUPPORTED`.** All 18 runs `ok`. The best arm was `W28_LR003` (median combined test mean 0.00142387) with all three tasks passing on all three seeds, beating the reference `W56_LR003` (0.00235587, all-three 1/3). Width effects are non-monotone and learning-rate dependent: at lr 0.003 the medians order W28 (0.001424) < W56 (0.002356) < W112 (0.012256); at lr 0.01 all widths are worse (0.003619 / 0.030777 / 0.672591, width 112 collapsing). Artifact/analysis verifier PASS 7/7; GPU training is not bitwise reproducible (documented). New learning attempts **18**; cumulative ledger **3,451**.

Fresh data seed `2026135200`, model seeds `2026135201..5203`. Raw uniform[-1,1]^2 split train2048/probe512/validation512/test2048; shared basis `b=[.5u^2,.5v^2,.5uv]`; TaskA/B/C mixers as in the prereg; targets at read steps `[2,4,6]` of horizon 6. `CoupledActivationARC` (dense self-connected W, one-shot input, synchronous updates, fixed readout `(h[12]-h[13])/sqrt(2)`, GELU), task-channel input, Adam batch32 clip1, gate all3 outputs NMSE<=0.01 per task, CUDA, per-run CPU timing. Protocol: Phase1 TaskA 2,000 updates; stages B and C 10 blocks x 200 updates each with the fixed 2:1 replay vector `[2,1]` (stage B: 2 x A; stage C: 2 x A + 1 x B), plain gradient average.

## Arms (6 x 3 seeds = 18 runs)

`W28_LR003`, `W28_LR010`, `W56_LR003` (reference = committed usable config), `W56_LR010`, `W112_LR003`, `W112_LR010`.

## Results (medians over 3 seeds; pass counts over 3 seeds)

| Arm | Width | lr | A pass | B pass | C pass | All-3 (/3) | A mean | B mean | C mean | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **W28_LR003** | 28 | .003 | 3/3 | 3/3 | 3/3 | **3** | 0.00073714 | 0.0009862 | 0.0026517 | **0.0014239** | 144 |
| W28_LR010 | 28 | .01 | 3/3 | 2/3 | 2/3 | 2 | 0.0024307 | 0.0040707 | 0.0043564 | 0.0036193 | 122 |
| W56_LR003 | 56 | .003 | 3/3 | 2/3 | 2/3 | 1 | 0.0011328 | 0.0036572 | 0.0024726 | 0.0023559 | 122 |
| W56_LR010 | 56 | .01 | 1/3 | 1/3 | 1/3 | 1 | 0.016112 | 0.036733 | 0.039485 | 0.030777 | 123 |
| W112_LR003 | 112 | .003 | 0/3 | 0/3 | 0/3 | 0 | 0.012206 | 0.021588 | 0.0040547 | 0.012256 | 127 |
| W112_LR010 | 112 | .01 | 1/3 | 1/3 | 1/3 | 1 | 0.57158 | 0.41075 | 0.67378 | 0.672591 | 123 |

- **Criteria:** `best_arm = W28_LR003`, `best_combined = 0.00142387 < reference 0.00235587`, all-three 3 >= 1, best != reference -> `tuning_improves = true` -> `H06_WIDTH_LR_REPLAY_V1_SUPPORTED`. `best_width_is_56 = false`; `best_lr_is_0003 = true`.
- **Scaling reading:** under this replay protocol the smallest tested width is best; width 112 does not even pass any task gate at lr 0.003. This contradicts a simple "wider is better" scaling picture and is consistent with the earlier non-monotone width results. It does NOT establish that width 28 is universally optimal (one protocol, one dataset, 3 seeds, one activation).
- **Pre-run freeze corrections (no training started, no run affected):** manifest filename and the manifest's dataset path literal were corrected before the first run; regenerated dataset byte-identical (raw SHA256 `6df0a246692c81c6ab97a0289c728dd38edb722154f70787be0999343d51a58a`). See `prerun_freeze_corrections.txt`.

## Verification and limits

Artifact/analysis verifier `h06wl_verify.py`: **PASS 7/7**. Pre-run manifest 9 text hashes + dataset SHA256 `6df0a246...a58a`; archive 37 files / 955,143 bytes full hashes (data1, records18, checkpoints18); 18-run grid; summary recomputed from records; criteria/verdicts recomputed; ledger (18 new, prior 3,433, cumulative 3,451) recomputed. GPU training replay is not bitwise reproducible (cuBLAS nondeterminism documented in prior GPU studies), so verification is artifact/analysis based. Limits: synthetic shared-basis three-task quadratic proxy, GELU coupled ARC core, widths 28/56/112, two learning rates, 6,000 updates, 3 fresh seeds, CUDA; no circuit equivalence, cumulative-capability proof, unknown primitives, language/KV-cache/scaled architecture, biological or broad H06/R05/R12/final-target claim.
