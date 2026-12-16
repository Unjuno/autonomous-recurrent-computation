# H06/R05 partial circuit-sharing via shared core plus task-specific low-rank corrections v2 — result report

Date: 2026-12-16 (Asia/Tokyo; completed 2026-12-17). Prereg: `../preregistration/H06_PARTIAL_SHARING_V2.md`; experiment: `../experiments/h06_partial_sharing_v2/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** primary `H06_PARTIAL_SHARING_SUPPORTED` (narrow: PARTIAL_R2 meets quality non-inferiority and resource-reduction criteria); R1/FULL fail quality, R4 fails resource reduction; independent verifier PASS 6/6; new attempts 18; ledger 1,919/2,000 (remaining 81).

Fresh data seed 2026126600, model seeds 2026126601–6603. Two synthetic tasks share quadratic basis `b(u,v)=[0.5u²,0.5v²,0.5uv]` with fixed mixing `M1`, `M2`; raw uniform[-1,1]^2 train2048/validation512/test1024. Width14 K1 A2, uniform task-channel input for all groups, horizon6, active times [1,3,5], 5000 updates, batch32, Adam lr0.001, clip1.0, CPU single thread, gate all active NMSE≤0.01; 6 configurations×3 seeds=18 runs all `ok`, all tests pass.

- `DEDICATED_A/B`: literal two separate models (308 params each, pair616).
- `FULL_SHARED`: one model (308 params) with task-channel input.
- `PARTIAL_R1/R2/R4`: shared core `W0,c` + task-specific correction `Δ_t=U_tV_t`, `W_t=W0+Δ_t`, params364/420/532.

## Results (medians over 3 seeds)

Dedicated baseline: pass count6/6; params616; median physical wiring L1 92.1255; median avg test NMSE 0.00051368.

| Group | Task pass | Median ratio vs dedicated avg | Params | Median physical wiring L1 | Median effective task wiring | Quality | Resource (−20%) | Verdict |
|---|---:|---:|---:|---:|---:|---|---|---|
| DEDICATED pair | 6/6 | 1.0000 | 616 | 92.1255 | 92.1255 | baseline | baseline | baseline |
| FULL_SHARED | 6/6 | 3.8050 | 308 | 47.2524 | 94.5048 | false | true | NOT_SUPPORTED |
| PARTIAL_R1 | 6/6 | 2.6491 | 364 | 55.7184 | 93.2381 | false | true | NOT_SUPPORTED |
| PARTIAL_R2 (primary) | 6/6 | 0.8077 | 420 | 62.1825 | 92.7060 | true | true | **SUPPORTED** |
| PARTIAL_R4 | 6/6 | 0.9426 | 532 | 72.0827 | 92.2117 | true | false | NOT_SUPPORTED |

- Frozen criteria: quality non-inferior iff pass count≥6 and median ratio≤1.25; resource reduction iff params≤0.8×616=492.8 and median physical wiring≤0.8×92.1255=73.70. PARTIAL_R2 satisfies both: ratio0.8077, params420 (−31.8%), wiring62.18 (−32.5%) → `H06_PARTIAL_SHARING_SUPPORTED`, `H06_PARTIAL_R2_SHARING_SUPPORTED`.
- Per-seed R2 ratios: seed2026126601 0.8077, seed2026126602 1.6205, seed2026126603 0.6713 (median0.8077); one seed ratio >1.25 is preserved and no per-seed non-inferiority claim is made. All R2 task tests pass 3/3.
- Rank/resource tradeoff: R1 correction too weak (median ratio2.649); R2 preserves quality with ~32% fewer physical params/wiring; R4 preserves quality (0.9426) but misses 20% parameter-reduction threshold (532>492.8); full sharing halves resources but ratio3.805 fails quality. Effective per-task wiring sums remain ~92.2–94.5 across variants, confirming saving is physical reuse of shared core rather than lower effective task matrix complexity.
- CPU single-thread: dedicated ~2.9s/run, shared/partial ~5.8–6.3s/run (two task gradients/update); not a wall-clock efficiency claim.
- **Preserved failure:** attempt1 frozen runner completed 9 runs (dedicated6 + full-shared3), then crashed parsing `PARTIAL_R1` via `split('R')[1]`; error saved in `attempt1_runner_error.txt`; v1 script unchanged. `h06ps_runner_v2.py` fixed only parsing to `rsplit`, validated/reused 9 existing records and completed 9 partial runs; planned unique runs remain18.

## Verification and artifacts

- Independent verifier `src/h06ps_verify.py`: **PASS 6/6** (`experiments/h06_partial_sharing_v2/verification.json`): 8 pre-run text hashes + dataset SHA256 `cb0c0a813898908bb62d0614982be99a43025463d26c7689b2f1fcf7409c50f9`; archive `archive_manifest.csv` 37 files / 441,620 bytes full hashes (data1, records18, checkpoints18); expected 18-run grid all `ok`; checkpoint replay reconstructs partial effective matrices, verifies quality/pass/params/physical+effective wiring with max abs diff0; criteria/verdicts/baseline/ledger (18 new, prior1,901, cumulative1,919/2,000) recomputed.
- Code: `src/h06ps_freeze.py`, `src/h06ps_runner.py`, `src/h06ps_runner_v2.py`, `src/h06ps_archive_manifest.py`, `src/h06ps_verify.py`; config `configs/h06_partial_sharing_v2.json`; prereg `preregistration/H06_PARTIAL_SHARING_V2.md`; experiment `experiments/h06_partial_sharing_v2/`; external archive `~/ARC_Library/ARC_AOS_h06_partial_sharing_v2` (37 files, manifest committed).
- Limits: one width14 K1 A2, two synthetic composite tasks sharing quadratic basis, 3 fresh seeds, 5000 updates, task-channel input, CPU only; physical param/wiring reduction via low-rank corrections, not build/transport/movement economics, contention, arbitrary task families, biological validation, broad H06/R05 or final-target verification.
