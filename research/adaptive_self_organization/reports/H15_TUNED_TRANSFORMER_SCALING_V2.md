# H15/R16/R17 tuned Transformer width-scaling multi-task pilot v2 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/H15_TUNED_TRANSFORMER_SCALING_V2.md`; experiment: `../experiments/h15_tuned_transformer_scaling_v2/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H15_TUNED_TFSCALE_ARC_QUALITY_NOT_SUPPORTED` and `H15_TUNED_TFSCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`; independent verifier PASS 6/6; new attempts 54; ledger 1,973/2,000 (remaining 27).

Fresh data seed 2026126700, model seeds 2026126701–6703. Tasks: polynomial `[0.5u²,0.5uv,0.5u³]`, nonpolynomial `[0.5sin(πu),0.5|v|,0.5u/(1+v²)]`; raw uniform[-1,1]^2 train2048/validation512/test2048; horizon6, active[1,3,5], batch32, 6000 updates, CPU single thread, gate NMSE≤0.01. 9 models×2 tasks×3 seeds=54 runs all `ok`.

- ARC_N14/N28/N56 fixed lr0.001, params308/1008/3584, MAC1176/4704/18816.
- Transformer2L (learned positional embeddings, 2 layers, nhead2, ff16/32/48, dropout0), d8/d16/d24 × LR{0.001,0.003}, params1281/4609/9985, MAC6264/24816/55656; validation selection per task/width. Selected: polynomial D8/D16/D24 all LR0010; nonpolynomial D8 LR0010, D16 LR0010, D24 LR0030.

## Results (medians over 3 seeds)

| Task | Model | Params | MAC/ex | Test pass | Median test mean NMSE | CPU s |
|---|---|---:|---:|---:|---:|---:|
| polynomial | ARC_N14 | 308 | 1,176 | 3/3 | 0.00021059 | 3.33 |
| polynomial | ARC_N28 | 1,008 | 4,704 | 3/3 | **0.00007531** | 4.06 |
| polynomial | ARC_N56 | 3,584 | 18,816 | 3/3 | 0.00010516 | 5.52 |
| polynomial | TF2L_D8_LR0010 | 1,281 | 6,264 | 3/3 | 0.00105269 | 22.17 |
| polynomial | TF2L_D16_LR0010 | 4,609 | 24,816 | 3/3 | 0.00178314 | 22.69 |
| polynomial | TF2L_D24_LR0010 | 9,985 | 55,656 | 3/3 | 0.00066626 | 23.70 |
| nonpolynomial | ARC_N14 | 308 | 1,176 | 3/3 | 0.00171609 | 3.50 |
| nonpolynomial | ARC_N28 | 1,008 | 4,704 | 3/3 | 0.00091570 | 4.39 |
| nonpolynomial | ARC_N56 | 3,584 | 18,816 | 3/3 | 0.00129491 | 6.03 |
| nonpolynomial | TF2L_D8_LR0010 | 1,281 | 6,264 | 3/3 | 0.00082036 | 22.05 |
| nonpolynomial | TF2L_D16_LR0010 | 4,609 | 24,816 | 3/3 | 0.00089489 | 22.28 |
| nonpolynomial | TF2L_D24_LR0030 | 9,985 | 55,656 | 3/3 | **0.00041862** | 23.55 |

- Largest-scale ARC_N56 vs selected TF_D24:
  - Polynomial: both3/3; ARC 0.00010516 ≤0.00066626; params3584≤9985, MAC18816≤55656 → quality true, param/MAC true.
  - Nonpolynomial: both3/3; ARC 0.00129491 >0.00041862; params/MAC smaller but quality false → quality false, param/MAC false.
  - Overall both tasks required → `H15_TUNED_TFSCALE_ARC_QUALITY_NOT_SUPPORTED`, `H15_TUNED_TFSCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`.
- Nuances: ARC_N28 is actually the best ARC width on both tasks (.00007531 poly, .00091570 nonpoly), and ARC 3-point scaling is non-monotone on both tasks (N28 better than N56). TF improves D8→D24 on both tasks but polynomial D16 worse than D8. Nonpolynomial TF_D8 .00082036 beats ARC_N28 .00091570 (and N56 .00129491) with MAC6264 vs4704 but params1281>1008; not a clean efficiency win. Non-selected LRs failed some seeds (poly D8 LR0030 2/3, D16 LR0030 2/3); selected candidates all3/3.
- Descriptive scaling (selected TF): ARC params×11.64, MAC×16; TF params×7.79, MAC×8.89. Log-log slopes poly ARC −0.2766/TF −0.1589; nonpoly ARC −0.1102/TF −0.2878 (3 points only; no scaling-law claim). CPU ARC3.3–6.0s vs TF22–24s, implementation-confounded.

## Verification and artifacts

- Independent verifier `src/h15tfs_verify.py`: **PASS 6/6** (`experiments/h15_tuned_transformer_scaling_v2/verification.json`): 9 pre-run text hashes + dataset SHA256 `75a3f216319e53df7d1b66fa5eee527c0c9729283bc433567d7cb2cc8f0bf2df`; archive 109 files / 1,881,767 bytes full hashes (data1, records54, checkpoints54); 54-run grid all `ok`; replay max diff9.374e-9 ≤1e-6 with params/MAC/pass/flags; summary, validation-only selections, criteria, scaling, verdicts and ledger (54 new, prior1919, cumulative1973/2000) recomputed.
- Code: `src/h15tfs_freeze.py`, `src/h15tfs_runner.py`, `src/h15tfs_archive_manifest.py`, `src/h15tfs_verify.py`, reused frozen `src/h15_tf2_model.py`/`model_kernel_v1.py`; config `configs/h15_tuned_transformer_scaling_v2.json`; prereg `preregistration/H15_TUNED_TRANSFORMER_SCALING_V2.md`; experiment `experiments/h15_tuned_transformer_scaling_v2/`; external archive `~/ARC_Library/ARC_AOS_h15_tuned_transformer_scaling_v2` (109 files, manifest committed).
- Limits: two synthetic tasks, 3 fresh seeds, 6000 updates, Transformer widths8/16/24 with 2-LR validation grid, ARC widths14/28/56 fixed lr, CPU/PyTorch-vs-NumPy timing confounded; no d32+/Mamba/RWKV/modern LLM/language/KV-cache/GPU/FLOP-matched/theorem or broad H15/R16/R17/final-target verification.
