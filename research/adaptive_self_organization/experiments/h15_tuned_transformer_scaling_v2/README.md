# H15/R16/R17 tuned Transformer width-scaling multi-task pilot v2

Status: **COMPLETE — `H15_TUNED_TFSCALE_ARC_QUALITY_NOT_SUPPORTED`, `H15_TUNED_TFSCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`; independent verifier PASS 6/6.** New learning attempts **54**; ledger **1,973/2,000** (remaining 27).

Fresh data seed 2026126700, model seeds 2026126701–6703. Two synthetic tasks from raw uniform[-1,1]^2 points (train2048/validation512/test2048): polynomial `[0.5u²,0.5uv,0.5u³]` and nonpolynomial `[0.5sin(πu),0.5|v|,0.5u/(1+v²)]`; horizon6, active times [1,3,5], batch32, 6000 updates, clip1.0, gate all-output NMSE≤0.01, CPU single thread. 9 configurations ×2 tasks ×3 seeds=54 runs all `ok`.

- ARC fixed-state K1 A2 widths14/28/56, lr0.001, params308/1008/3584, analytic MAC/example 1,176/4,704/18,816.
- Transformer `Transformer2LBaseline` learned positional embeddings, 2 encoder layers, nhead2, ff=2×d_model (16/32/48), dropout0, widths d8/d16/d24, LR candidates {0.001,0.003} validation-selected per task/width. Params 1,281/4,609/9,985; analytic MAC/example 6,264/24,816/55,656.
- Validation selection (highest val pass count, lower median val mean NMSE, fixed LR0010/0030 order):
  - polynomial: D8 LR0010, D16 LR0010, D24 LR0010
  - nonpolynomial: D8 LR0010, D16 LR0010, D24 LR0030

## Final test results (medians over 3 seeds; pass count/3)

| Task | Model | Params | MAC/ex | Test pass | Median test mean NMSE | Median CPU s |
|---|---|---:|---:|---:|---:|---:|
| polynomial | ARC_N14 | 308 | 1,176 | 3/3 | 0.00021059 | 3.33 |
| polynomial | ARC_N28 | 1,008 | 4,704 | 3/3 | **0.00007531** | 4.06 |
| polynomial | ARC_N56 | 3,584 | 18,816 | 3/3 | 0.00010516 | 5.52 |
| polynomial | TF2L_D8_LR0010 (selected) | 1,281 | 6,264 | 3/3 | 0.00105269 | 22.17 |
| polynomial | TF2L_D16_LR0010 (selected) | 4,609 | 24,816 | 3/3 | 0.00178314 | 22.69 |
| polynomial | TF2L_D24_LR0010 (selected) | 9,985 | 55,656 | 3/3 | 0.00066626 | 23.70 |
| nonpolynomial | ARC_N14 | 308 | 1,176 | 3/3 | 0.00171609 | 3.50 |
| nonpolynomial | ARC_N28 | 1,008 | 4,704 | 3/3 | 0.00091570 | 4.39 |
| nonpolynomial | ARC_N56 | 3,584 | 18,816 | 3/3 | 0.00129491 | 6.03 |
| nonpolynomial | TF2L_D8_LR0010 (selected) | 1,281 | 6,264 | 3/3 | 0.00082036 | 22.05 |
| nonpolynomial | TF2L_D16_LR0010 (selected) | 4,609 | 24,816 | 3/3 | 0.00089489 | 22.28 |
| nonpolynomial | TF2L_D24_LR0030 (selected) | 9,985 | 55,656 | 3/3 | **0.00041862** | 23.55 |

- Largest-scale matched comparison ARC_N56 vs validation-selected TF_D24:
  - **Polynomial:** both3/3; ARC_N56 0.00010516 ≤ TF_D24_LR0010 0.00066626; ARC params3,584 ≤9,985 and MAC18,816≤55,656 → quality true, param/MAC efficiency true.
  - **Nonpolynomial:** both3/3; ARC_N56 0.00129491 > TF_D24_LR0030 0.00041862; params/MAC smaller but quality false → quality false, param/MAC efficiency false.
  - Overall requires both tasks → quality **`H15_TUNED_TFSCALE_ARC_QUALITY_NOT_SUPPORTED`**, param/MAC **`H15_TUNED_TFSCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`**.
- Nuance: ARC_N28 (not N56) was best ARC on both tasks (poly .00007531, nonpoly .00091570); 3-point scaling is non-monotone for ARC on both tasks (N28 better than N56). TF improves from D8 to D24 on both tasks but polynomial D16 worse than D8; TF D8 nonpolynomial .00082036 beats both ARC_N28 .00091570 and ARC_N56 .00129491 with fewer params (1,281<1,008? actually 1,281 > 1,008 params but MAC 6,264>4,704), not a clean efficiency result.
- Descriptive 3-point scaling (validation-selected TF per width): ARC params 308–3,584 (11.64×), MAC 1,176–18,816 (16×); TF params 1,281–9,985 (7.79×), MAC 6,264–55,656 (8.89×). Slopes log NMSE vs log params: polynomial ARC −0.2766, TF −0.1589; nonpolynomial ARC −0.1102, TF −0.2878 (3 points only; no scaling-law claim). CPU ~3.3–6.0s ARC vs ~22–24s TF, NumPy-vs-PyTorch confounded.
- Some non-selected LR candidates failed gate/seeds (polynomial D8 LR0030 pass2/3, D16 LR0030 pass2/3; all selected candidates passed3/3 both tasks).

## Verification and limits

Independent verifier `h15tfs_verify.py`: **PASS 6/6**. Pre-run manifest9 text files + dataset SHA256 `75a3f216319e53df7d1b66fa5eee527c0c9729283bc433567d7cb2cc8f0bf2df`; archive **109 files / 1,881,767 bytes** full-hash checked (data1, records54, checkpoints54); 54-run grid all `ok`; replay max NMSE diff 9.374e-9 ≤1e-6, params/MAC/quality flags; summary, validation-only selections, criteria, descriptive scaling, verdicts and ledger (54 new, cumulative1,973/2,000) recomputed. Limits: two synthetic tasks, 3 fresh seeds, 6000 updates, Transformer widths8/16/24 with 2 LR candidates selected on validation, ARC widths14/28/56 fixed lr, CPU/PyTorch-vs-NumPy timing confounded; no d32+/Mamba/RWKV/modern LLM/language/KV-cache/GPU/FLOP-matched/theorem or broad H15/R16/R17/final-target claim.
