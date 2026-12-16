# H08/R07 autonomous multi-task basis transfer probe v4

Status: **COMPLETE — `H08_V4_TRANSFER_NOT_SUPPORTED_CONFOUNDED`; transfer comparisons all favored shared pretraining, but disjoint Q pretraining control reached only 5/6 task passes (not fully learned), so strict control-validity criterion fails; independent verifier PASS 6/6.** New learning attempts **15**; ledger **1,988/2,000** (remaining 12).

Fresh data seed 2026126800, model seeds 2026126801–6803. Width14 K1 A2 horizon6, active times[1,3,5], task-channel input, batch32, Adam lr0.001, clip1.0, gate0.01, CPU single thread. P quadratic basis vs disjoint nonpolynomial Q basis; P_task1/P_task2 shared pretraining tasks, Q_task1/Q_task2 disjoint pretraining tasks, held-out P_task3 fine-tune. Pretrain **10,000** updates (longer than v3's 5000), fine-tune1,000, scratch total11,000 capture@1000. 5 groups×3 seeds=15 runs all `ok`.

## Results (medians over3 seeds; pretrain pass counts are per-task out of6)

| Group | Final val pass | Final test pass | Median final test mean NMSE | Median CPU s | Pretrain task pass |
|---|---:|---:|---:|---:|---:|
| shared_pretrain | 3/3 | 3/3 | 0.00078657 | 11.36 | **6/6** |
| disjoint_pretrain | 2/3 | 2/3 | 0.00368810 | 12.00 | **5/6** |
| shared_finetune (P_task3) | 3/3 | 3/3 | 0.00369207 | 0.63 | - |
| disjoint_finetune (P_task3) | 0/3 | 0/3 | 0.02155923 | 0.66 | - |
| scratch_total P_task3 final@11000 | 3/3 | 3/3 | 0.00013935 | 6.38 | - |
| scratch_total captured@1000 | 1/3 | 1/3 | 0.00600010 | - | - |

- **Transfer criteria (frozen):**
  - shared_finetune test pass3 ≥ scratch@1000 pass1 → true.
  - median shared/scratch@1000 ratio **0.4855** <1, all3 seeds<1 (values .2189/.4855/.7085) → true.
  - median shared/disjoint_finetune ratio **0.1713** <1, all3<1 (.1713/.0331/.5730) → true.
  - shared_finetune pass3 ≥ disjoint_finetune pass0 → true.
- **Control validity (new frozen criterion):** both shared_pretrain and disjoint_pretrain task pass counts must be6/6. Shared is6/6; disjoint is **5/6** (seed2026126802 failed one of the two Q tasks; task-level Q passes: Q_task1 3/3? see records, Q_task2 2/3 → total5/6). Therefore control_valid=false and verdict **`H08_V4_TRANSFER_NOT_SUPPORTED_CONFOUNDED`**, not supported despite all transfer ratios favoring shared pretraining.
- The longer pretraining improved disjoint Q control from v3's 0/3 seed-level both-task pass to2/3 all-task pass and5/6 task passes, and shared/scratch ratio widened from v3 .1262 (5000 updates, scratch@1000 .02104) to .4855 here because scratch@1000 improved to .00600 with longer/other-seed trajectory; still all ratios favor shared. This is a transparent confound/negative under strict prereg rules, not a clean basis-transfer claim.
- Scratch final after11,000 updates achieves .00013935 (3/3 pass), far better than shared_finetune .003692; no total-budget or long-horizon advantage claim.
- Shared finetune retention etc in `analysis.json`/records; no unknown primitive discovery, unnamed/independence/equivalence or circuit claim. Broad H08/R07 remains **NOT_VERIFIED**.

## Verification and limits

Independent verifier `h08d_verify.py`: **PASS 6/6**. Pre-run manifest8 text files + dataset raw SHA256 `316163b94f437b6680b1dbe6f6ded84aefef63344f7ed1f31f91afcb9c90d684`; archive **31 files / 771,723 bytes** full-hash checked (data1, records15, checkpoints15); 15-run grid all `ok`; replay of all checkpoints and captured@1000 metrics max abs diff **0**; summary, pretrain task counts, control_valid, paired ratios, criteria, verdict and ledger(15 new, cumulative1,988/2,000) recomputed. Limits: one width14 K1 A2, two fixed latent primitive sets, two pretraining composites each, one held-out composite,3 fresh seeds,10,000+1,000/11,000 updates, CPU only; no unknown primitive discovery, unnamed/equivalence/circuit claim, language or final-target verification.
