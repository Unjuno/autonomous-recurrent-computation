# H15/R16/R17 tuned GRU width-scaling multi-task pilot v1 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/H15_TUNED_GRU_SCALING_V1.md`; experiment: `../experiments/h15_tuned_gru_scaling_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H15_TUNED_GRUSCALE_ARC_QUALITY_NOT_SUPPORTED` and `H15_TUNED_GRUSCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`; independent verifier PASS 6/6; new attempts72; cumulative ledger2,150.

Fresh data seed2026127500, model seeds2026127501–7503. Tasks polynomial `[0.5u²,0.5uv,0.5u³]`, nonpolynomial `[0.5sin(πu),0.5|v|,0.5u/(1+v²)]`; raw uniform[-1,1]^2 train2048/val512/test2048; horizon6 active[1,3,5], batch32,6000 updates,CPU single thread,gate NMSE≤0.01.12 configs×2 tasks×3 seeds=72 runs all `ok`.

- ARC widths14/28/56 lr.001 params308/1008/3584 MAC1176/4704/18816.
- GRUBaseline hidden8/16/32 × LR{.0003,.001,.003}; params297/977/3489 MAC1467/5235/19683; validation selection per task/width chose LR0030 everywhere.

## Results (medians over3 seeds)

| Task | Model | Params | MAC/ex | Test pass | Median test mean NMSE | CPU s |
|---|---|---:|---:|---:|---:|---:|
| polynomial | ARC_N14 | 308 | 1,176 | 3/3 | 0.00017232 | 3.28 |
| polynomial | ARC_N28 | 1,008 | 4,704 | 3/3 | **0.00004467** | 4.14 |
| polynomial | ARC_N56 | 3,584 | 18,816 | 3/3 | 0.00008946 | 5.78 |
| polynomial | GRU_H8_LR0030 | 297 | 1,467 | 3/3 | 0.00048482 | 11.31 |
| polynomial | GRU_H16_LR0030 | 977 | 5,235 | 3/3 | 0.00016474 | 11.12 |
| polynomial | GRU_H32_LR0030 | 3,489 | 19,683 | 3/3 | 0.00007109 | 11.61 |
| nonpolynomial | ARC_N14 | 308 | 1,176 | 2/3 | 0.00244337 | 3.50 |
| nonpolynomial | ARC_N28 | 1,008 | 4,704 | 3/3 | 0.00155007 | 4.45 |
| nonpolynomial | ARC_N56 | 3,584 | 18,816 | 3/3 | 0.00071150 | 5.95 |
| nonpolynomial | GRU_H8_LR0030 | 297 | 1,467 | 1/3 | 0.00565029 | 11.58 |
| nonpolynomial | GRU_H16_LR0030 | 977 | 5,235 | 3/3 | 0.00050399 | 11.19 |
| nonpolynomial | GRU_H32_LR0030 | 3,489 | 19,683 | 3/3 | **0.00048237** | 11.75 |

- ARC_N56 vs selected GRU_H32: polynomial both3/3, ARC .00008946>.00007109 quality false; ARC params3584>3489 while MAC18816<19683 → param/MAC false. Nonpoly both3/3, ARC .00071150>.00048237 quality false; params3584>3489/MAC18816<19683 → param/MAC false. Overall both verdicts NOT_SUPPORTED.
- ARC_N28 best ARC polynomial .00004467; ARC nonmonotone polynomial (N28<N56<N14). GRU improves monotonically width on both tasks; GRU_H16 .00050399 nonpoly nearly matches H32 .00048237 at977 params/5235 MAC. Selected LR0030 all tasks/widths; many lower LR candidates failed gate (e.g., poly H8 LR0003 0/3; nonpoly H8 LR0030 only1/3).
- Descriptive 3-point scaling: ARC params×11.64/MAC×16, GRU params×11.75/MAC×13.42. Slopes log NMSE vs log params poly ARC −0.2577/GRU −0.7779; nonpoly ARC −0.5040/GRU −0.9878 (3 points only; no scaling-law claim). CPU ARC3.3–6.0s vs GRU~11–12s, confounded.

## Verification and artifacts

- Independent verifier `src/h15gsc_verify.py`: **PASS 6/6** (`experiments/h15_tuned_gru_scaling_v1/verification.json`):9 pre-run text hashes+dataset SHA256 `e9c9fe158d22b7b9bdfabff5535f6b0ede9c6168e47044f06368e4770b223f9e`; archive145 files/1,275,847 bytes full hashes(data1,records72,checkpoints72);72-run grid all `ok`; replay max diff0 with params/MAC/pass flags; summary, selections, criteria, scaling, verdicts and ledger(72 new,prior2078,cumulative2150) recomputed.
- Code: `src/h15gsc_freeze.py`, `src/h15gsc_runner.py`, `src/h15gsc_archive_manifest.py`, `src/h15gsc_verify.py`, reused frozen`src/h15_gru_model.py`/`model_kernel_v1.py`; config `configs/h15_tuned_gru_scaling_v1.json`; prereg `preregistration/H15_TUNED_GRU_SCALING_V1.md`; experiment `experiments/h15_tuned_gru_scaling_v1/`; external archive `~/ARC_Library/ARC_AOS_h15_tuned_gru_scaling_v1`.
- Limits: two synthetic tasks,3 fresh seeds,6000 updates,GRU widths8/16/32 with3-point validation LR grid,ARC widths14/28/56 fixed lr,CPU/PyTorch-vs-NumPy timing confounded; no Transformer/Mamba/RWKV/modern LLM/multi-width Transformer scaling/language/KV-cache/theorem or broad H15/R16/R17/final-target claim. Prior broad claims remain NOT_VERIFIED.
