# H15/R16/R17 tuned GRU width-scaling multi-task pilot v1

Status: **COMPLETE — `H15_TUNED_GRUSCALE_ARC_QUALITY_NOT_SUPPORTED`, `H15_TUNED_GRUSCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`; independent verifier PASS 6/6.** New learning attempts **72**; cumulative ledger **2,150** under user-authorized no-fixed-cap phase.

Fresh data seed2026127500, model seeds2026127501–7503. Two synthetic tasks from raw uniform[-1,1]^2 points (train2048/validation512/test2048): polynomial `[0.5u²,0.5uv,0.5u³]` and nonpolynomial `[0.5sin(πu),0.5|v|,0.5u/(1+v²)]`; horizon6, active outputs[1,3,5], batch32, 6000 updates, clip1.0, gate all-output NMSE≤0.01, CPU single thread. 12 configurations×2 tasks×3 seeds=72 runs all `ok`.

- ARC K1 A2 widths14/28/56, lr0.001, params308/1008/3584, analytic MAC/example1,176/4,704/18,816.
- `GRUBaseline` hidden8/16/32 × LR{0.0003,0.001,0.003}: params297/977/3,489, analytic MAC/example1,467/5,235/19,683. Validation-only LR selection per task/width: highest val pass count, lower median val mean NMSE, fixed LR order. **All selected widths/tasks chose LR0030.**

## Final test results (medians over3 seeds; pass count/3)

| Task | Model | Params | MAC/ex | Test pass | Median test mean NMSE | Median CPU s |
|---|---|---:|---:|---:|---:|---:|
| polynomial | ARC_N14 | 308 | 1,176 | 3/3 | 0.00017232 | 3.28 |
| polynomial | ARC_N28 | 1,008 | 4,704 | 3/3 | **0.00004467** | 4.14 |
| polynomial | ARC_N56 | 3,584 | 18,816 | 3/3 | 0.00008946 | 5.78 |
| polynomial | GRU_H8_LR0030 (selected) | 297 | 1,467 | 3/3 | 0.00048482 | 11.31 |
| polynomial | GRU_H16_LR0030 (selected) | 977 | 5,235 | 3/3 | 0.00016474 | 11.12 |
| polynomial | GRU_H32_LR0030 (selected) | 3,489 | 19,683 | 3/3 | 0.00007109 | 11.61 |
| nonpolynomial | ARC_N14 | 308 | 1,176 | 2/3 | 0.00244337 | 3.50 |
| nonpolynomial | ARC_N28 | 1,008 | 4,704 | 3/3 | 0.00155007 | 4.45 |
| nonpolynomial | ARC_N56 | 3,584 | 18,816 | 3/3 | 0.00071150 | 5.95 |
| nonpolynomial | GRU_H8_LR0030 (selected) | 297 | 1,467 | 1/3 | 0.00565029 | 11.58 |
| nonpolynomial | GRU_H16_LR0030 (selected) | 977 | 5,235 | 3/3 | 0.00050399 | 11.19 |
| nonpolynomial | GRU_H32_LR0030 (selected) | 3,489 | 19,683 | 3/3 | **0.00048237** | 11.75 |

- Largest-scale matched comparison ARC_N56 vs validation-selected GRU_H32:
  - **Polynomial:** both3/3; ARC_N56 0.00008946 > GRU_H32_LR0030 0.00007109 → quality false; ARC params3,584 >3,489 (not smaller) though MAC18,816<19,683 → param/MAC false.
  - **Nonpolynomial:** both3/3; ARC_N56 0.00071150 > GRU_H32 0.00048237 → quality false; ARC params3,584>3,489, MAC18,816<19,683 → param/MAC false.
  - Overall both tasks required → quality **`H15_TUNED_GRUSCALE_ARC_QUALITY_NOT_SUPPORTED`**, param/MAC **`H15_TUNED_GRUSCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`**.
- ARC_N28 is best ARC on polynomial (.00004467) and close to N56 nonpoly (.001550 vs .000711); ARC scaling non-monotone polynomial (N28<N56<N14). GRU improves monotonically with width on both tasks (H8→H16→H32), with strong log-log slopes; GRU_H16 (977 params) nonpoly .00050399 nearly matches GRU_H32 .00048237 at much lower parameters/MAC, and GRU_H16 poly .00016474 vs H32 .00007109.
- Non-selected lower LRs often failed gate: polynomial H8 LR0003 pass0/3, nonpoly many lower LRs fail; selected LR0030 pass3/3 for polynomial all widths and nonpoly H16/H32, H8 selected only1/3. Some GRU H8 nonpoly still weak; strongest GRU widths robust.
- Descriptive 3-point scaling (selected LR per width): ARC params×11.64/MAC×16, GRU params×11.75/MAC×13.42. Log-log NMSE vs log params slopes: poly ARC −0.2577, GRU −0.7779; nonpoly ARC −0.5040, GRU −0.9878 (3 points only, no scaling-law claim). CPU ARC3.3–6.0s vs GRU~11–12s, NumPy-vs-PyTorch confounded.

## Verification and limits

Independent verifier `h15gsc_verify.py`: **PASS 6/6**. Pre-run manifest9 text files + dataset SHA256 `e9c9fe158d22b7b9bdfabff5535f6b0ede9c6168e47044f06368e4770b223f9e`; archive **145 files /1,275,847 bytes** full-hash checked (data1, records72, checkpoints72);72-run grid all `ok`; replay max NMSE diff0 ≤1e-6 with params/MAC/pass flags; summary, validation-only selections, criteria, descriptive scaling, verdicts and ledger(72 new, prior2078, cumulative2150) recomputed. Limits: two synthetic tasks,3 fresh seeds,6000 updates, GRU widths8/16/32 with3-point validation LR grid, ARC widths14/28/56 fixed lr, CPU/PyTorch-vs-NumPy timing confounded; no Transformer/Mamba/RWKV/modern LLM/multi-width Transformer scaling/language/KV-cache/theorem or broad H15/R16/R17/final-target claim.
