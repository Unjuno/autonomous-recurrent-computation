# H06/R05 partial circuit-sharing via shared core plus task-specific low-rank corrections v2

Status: **COMPLETE — primary `H06_PARTIAL_SHARING_SUPPORTED` (narrow); `PARTIAL_R2` passes quality non-inferiority + resource-reduction criteria; R1/FULL fail quality, R4 fails resource reduction; independent verifier PASS 6/6.** New learning attempts **18**; ledger **1,919/2,000** (remaining 81).

Fresh data seed 2026126600, model seeds 2026126601–6603. Two synthetic tasks share quadratic basis `b(u,v)=[0.5u²,0.5v²,0.5uv]` with fixed output mixing `M1=[[1,0,0.5],[0,1,0.5],[0.5,-0.5,1]]`, `M2=[[1,0.5,0],[0.5,1,0.5],[0,-0.5,1]]`; raw uniform[-1,1]^2 train2048/validation512/test1024. Input width14 with uniform task-channel encoding (`x0=0.5u, x1=0.5v, x[2+task_id]=0.5`) for all groups, horizon6, active times [1,3,5], 5000 updates, batch32, Adam lr0.001, clip1.0, CPU single thread, gate all 3 active NMSE≤0.01. 6 configurations ×3 seeds=18 runs all `ok`, all test pass.

- `DEDICATED_A`, `DEDICATED_B`: literal separate `(W_t,c_t)` models, 308 params each (pair 616); task-channel input.
- `FULL_SHARED`: one `(W0,c)` for both tasks, 308 params, one physical circuit.
- `PARTIAL_R1/R2/R4`: shared core `(W0,c)` + task-specific `Δ_t=U_tV_t` rank r, `W_t=W0+Δ_t`, physical params 364/420/532; shared core/c updated with averaged gradients, task-specific low-rank grads weighted 0.5.

## Results (medians over 3 seeds; dedicated baseline)

Dedicated baseline: task pass count **6/6**; pair params **616**; median physical wiring L1 **92.1255**; median dedicated avg test NMSE **0.00051368** (A 0.00055494, B 0.00047243).

| Group | Task pass | Median ratio vs dedicated avg | Params | Median physical wiring L1 | Median effective task wiring | Quality non-inferior | Resource reduction | Verdict |
|---|---:|---:|---:|---:|---:|---|---|---|
| DEDICATED pair | 6/6 | 1.000 | 616 | 92.1255 | 92.1255 | baseline | baseline | baseline |
| FULL_SHARED | 6/6 | 3.8050 | 308 | 47.2524 | 94.5048 | No | Yes | NOT_SUPPORTED |
| PARTIAL_R1 | 6/6 | 2.6491 | 364 | 55.7184 | 93.2381 | No | Yes | NOT_SUPPORTED |
| **PARTIAL_R2 (primary)** | **6/6** | **0.8077** | **420** | **62.1825** | 92.7060 | **Yes** | **Yes** | **SUPPORTED** |
| PARTIAL_R4 | 6/6 | 0.9426 | 532 | 72.0827 | 92.2117 | Yes | No (params 532>492.8) | NOT_SUPPORTED |

- Frozen criteria: quality non-inferior iff shared task pass count ≥ dedicated (6) and median seed ratio ≤1.25; resource reduction iff shared params ≤0.8×616 (=492.8) and median physical wiring ≤0.8×dedicated median (=73.70). R2 meets both: ratio0.8077, params420 (−31.8%), wiring62.18 (−32.5%). Thus primary **`H06_PARTIAL_SHARING_SUPPORTED`**. Verdicts: `H06_PARTIAL_R2_SHARING_SUPPORTED`; R1/FULL/R4 `...NOT_SUPPORTED`.
- Per-seed R2 ratios: seed2026126601 0.8077, 2026126602 1.6205 (above 1.25 individually), 2026126603 0.6713; median0.8077. The frozen criterion uses median ratio, so one seed's degradation remains transparent; all R2 tests pass 3/3 tasks.
- Rank pattern: rank1 partial correction too weak (median ratio2.649); rank2 preserves quality with 32% fewer params/wiring; rank4 preserves quality (0.9426) but loses 20% parameter-reduction criterion (532>492.8). Full sharing halves params/wiring but median NMSE ratio3.805 fails non-inferiority. Effective task wiring sums remain ~92–95 across all variants, showing physical sharing reduction rather than lower per-task effective matrix mass.
- CPU: dedicated ~2.9 s/run, shared/partial ~5.8–6.3 s/run (two task losses per update), single-thread CPU only; no wall-clock efficiency claim.
- **Preserved failure:** frozen v1 runner completed 9 runs (dedicated6 + full shared3) then crashed parsing `PARTIAL_R1` via `split('R')[1]`; `attempt1_runner_error.txt` records it and frozen v1 script remains unchanged. `h06ps_runner_v2.py` fixes only parsing (`rsplit`), validates/reuses the 9 existing records, and completed 9 partial runs; planned unique runs remain18.

## Verification and limits

Independent verifier `h06ps_verify.py`: **PASS 6/6**. Pre-run manifest 8 text files + dataset raw SHA256 `cb0c0a813898908bb62d0614982be99a43025463d26c7689b2f1fcf7409c50f9`; archive 37 files / 441,620 bytes full-hash checked (data1, records18, checkpoints18); 18-run grid all `ok`; checkpoint replay reconstructs `W_t=W0+U_tV_t`, verifies quality/pass flags, params, physical/effective wiring and per-seed ratios with max abs diff0; criteria, verdicts, baseline and ledger (18 new, cumulative1,919/2,000) recomputed. Limits: one width14 K1 A2, two synthetic composite tasks sharing a quadratic basis, 3 fresh seeds, 5000 updates, task-channel input, CPU only; physical parameter/wiring reduction via low-rank corrections, not build/transport/movement economics, contention, arbitrary task families, biological validation, complete H06/R05 or final-target verification.
