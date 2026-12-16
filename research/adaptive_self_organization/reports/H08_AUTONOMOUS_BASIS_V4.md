# H08/R07 autonomous multi-task basis transfer probe v4 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/H08_AUTONOMOUS_BASIS_V4.md`; experiment: `../experiments/h08_autonomous_basis_v4/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H08_V4_TRANSFER_NOT_SUPPORTED_CONFOUNDED`; independent verifier PASS 6/6; new attempts 15; ledger 1,988/2,000 (remaining12).

Fresh data seed2026126800, model seeds2026126801–6803. Width14 K1 A2 horizon6 active[1,3,5], task-channel input, batch32 lr0.001 clip1.0 gate0.01 CPU single thread. Fresh follow-up to v3 with pretraining lengthened from5,000 to **10,000** updates; fine-tune1,000 on held-out P_task3; scratch total11,000 capture@1,000. P quadratic basis vs disjoint nonpolynomial Q basis, M1/M2 pretraining mixers, M3 held-out P mixer. 5 groups×3 seeds=15 runs all `ok`.

## Results (medians over3 seeds)

| Group | Final val pass | Final test pass | Median final test mean NMSE | Median CPU s | Pretrain task pass |
|---|---:|---:|---:|---:|---:|
| shared_pretrain | 3/3 | 3/3 | 0.00078657 | 11.36 | 6/6 |
| disjoint_pretrain | 2/3 | 2/3 | 0.00368810 | 12.00 | **5/6** |
| shared_finetune P_task3 | 3/3 | 3/3 | 0.00369207 | 0.63 | - |
| disjoint_finetune P_task3 | 0/3 | 0/3 | 0.02155923 | 0.66 | - |
| scratch_total final@11000 | 3/3 | 3/3 | 0.00013935 | 6.38 | - |
| scratch captured@1000 | 1/3 | 1/3 | 0.00600010 | - | - |

- Frozen transfer criteria: pass3≥scratch1000 pass1 true; median shared/scratch1000 ratio .4855<1 with3/3<1 true; median shared/disjoint ratio .1713<1 with3/3<1 true; pass3≥disjoint pass0 true. All four transfer criteria favored shared pretraining.
- New control-validity condition required both pretrain groups to reach6/6 per-task passes. Shared=6/6, disjoint=**5/6** (seed2026126802 failed one of two Q tasks; all-task pass count2/3). Thus `control_valid=false` and verdict **`H08_V4_TRANSFER_NOT_SUPPORTED_CONFOUNDED`** under frozen rules.
- Longer pretraining improved disjoint Q control vs v3 (0/3 all-task seed pass→2/3; task passes5/6) but did not fully remove the control-learnability confound. Scratch@1000 also improved (.00600 vs v3 .02104), shrinking shared/scratch ratio (.4855 vs .1262) though still all3<1. Scratch final .00013935 far better than shared finetune .003692; no total-budget advantage.
- Per-seed paired ratios: shared/scratch1000 [.2189,.4855,.7085], shared/disjoint [.1713,.0331,.5730]. Detailed per-task retention/pretrain metrics in `analysis.json` and external records.
- Broad H08/R07 remains **NOT_VERIFIED**; no unknown primitive discovery, unnamed/independence/equivalence/circuit claim.

## Verification and artifacts

- Independent verifier `src/h08d_verify.py`: **PASS 6/6** (`experiments/h08_autonomous_basis_v4/verification.json`): 8 pre-run text hashes + dataset SHA256 `316163b94f437b6680b1dbe6f6ded84aefef63344f7ed1f31f91afcb9c90d684`; archive31 files /771,723 bytes full hashes (data1, records15, checkpoints15); 15-run grid all `ok`; replay all checkpoints and captured metrics max diff0; summary, pretrain task counts, control_valid, paired ratios, criteria, verdict and ledger(15 new, prior1973, cumulative1988/2000) recomputed.
- Code: `src/h08d_freeze.py`, `src/h08d_runner.py`, `src/h08d_archive_manifest.py`, `src/h08d_verify.py`, reused frozen `src/model_kernel_v1.py`; config `configs/h08_autonomous_basis_v4.json`; prereg `preregistration/H08_AUTONOMOUS_BASIS_V4.md`; experiment `experiments/h08_autonomous_basis_v4/`; external archive `~/ARC_Library/ARC_AOS_h08_autonomous_basis_v4` (31 files, manifest committed).
- Limits: one width14 K1 A2, two fixed latent primitive sets, two pretraining composites each, one held-out composite,3 fresh seeds,10,000+1,000/11,000 updates, CPU only; no unknown primitive discovery, unnamed/equivalence/circuit claim, language or final-target verification.
