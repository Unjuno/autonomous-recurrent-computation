# H15/R16/R17 tuned SSM/RWKV-style multi-task pilot v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H15_TUNED_SSM_RWKV_V1.md`; experiment: `../experiments/h15_tuned_ssm_rwkv_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdicts:** `H15_TUNED_SSMRWKV_ARC_QUALITY_SUPPORTED`; `H15_TUNED_SSMRWKV_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`; per-family: both SSM and RWKV quality supported, both param/MAC not supported; verifier PASS 6/6; new attempts 60; ledger 1,736/2000 (remaining 264).

Fresh data seed2026125700, model seeds2026125701–5703; tasks polynomial/nonpolynomial, raw train2048/val512/test2048, horizon6, 6000 updates, batch32, CPU single thread. 10 models ×2 tasks ×3 seeds=60 runs all `ok`: ARC_N14/N28 (params308/1008, MAC1176/4704); minimal selective diagonal SSM d16 (params113, MAC720) and minimal RWKV-style gated-decay recurrence d16 (params129, MAC720), each LR grid {0.0003,0.001,0.003,0.01}; validation-only selection per task.

## Selected comparison (medians across 3 seeds)

| Task | Model | Val pass | Test pass | Median test NMSE | Params | MAC/ex |
|---|---|---:|---:|---:|---:|---:|
| polynomial | ARC_N28 | 3/3 | 3/3 | **0.00007691** | 1008 | 4704 |
| polynomial | SSM_D16_LR0100 (selected) | 0/3 | 0/3 | 0.03603 | 113 | 720 |
| polynomial | RWKV_D16_LR0100 (selected) | 0/3 | 0/3 | 0.04115 | 129 | 720 |
| nonpolynomial | ARC_N28 | 3/3 | 3/3 | **0.001397** | 1008 | 4704 |
| nonpolynomial | SSM_D16_LR0100 (selected) | 0/3 | 0/3 | 0.10470 | 113 | 720 |
| nonpolynomial | RWKV_D16_LR0030 (selected) | 0/3 | 0/3 | 0.15651 | 129 | 720 |

- All 4 LRs of both minimal architectures failed test gate at every seed on both tasks (validation-selected best still far above .01 gate). ARC_N28 passed 3/3 and has lower median test NMSE on both tasks → quality true for both families/tasks → `H15_TUNED_SSM_ARC_QUALITY_SUPPORTED`, `H15_TUNED_RWKV_ARC_QUALITY_SUPPORTED`, overall `H15_TUNED_SSMRWKV_ARC_QUALITY_SUPPORTED`.
- Param/MAC efficiency false for both because ARC_N28 params1008 >113/129 and analytic MAC4704 >720 → per-family and overall `..._PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`.
- Result nuance: tuning LR raised these minimal SSM/RWKV-style baseline quality vs untuned h15_extra_arch_v1 (0/3 either way, lower medians) but never reached gate; ARC quality advantage is against very small 113/129-param baselines, not parameter-efficient. Minimal models omit full Mamba/RWKV convolutions/MLP/chunking.
- Verifier PASS 6/6: pre-run 9 hashes + dataset SHA `c58eb5fee6c0369a3aea671a97be556a33d0ca7bdf28825a2fbd2fac6638dc63`; 121-file archive/736,218 bytes full hash; 60-run grid/records; checkpoint replay ARC/PyTorch max abs diff0 (≤1e-6); summary/selection/criteria/verdict/ledger recomputed. No failure occurred.
- Limits: two synthetic tasks, 3 fresh seeds, one d16 hidden size per minimal SSM/RWKV-style architecture, 4-point LR grid, ARC widths14/28, 6000 updates, CPU/NumPy-vs-PyTorch timing confounded. No full Mamba/RWKV blocks, Transformer/multi-width scaling, language/KV-cache, theorem or broad H15/R16/R17/final-target claim.
