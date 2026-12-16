# H15/R16/R17 extra-architecture baseline pilot v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H15_EXTRA_ARCH_V1.md`; experiment: `../experiments/h15_extra_arch_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H15_EXTRA_ARCH_ARC_QUALITY_SUPPORTED`; `H15_EXTRA_ARCH_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED` (both matched SSM and RWKV-style comparisons NOT_SUPPORTED for param/MAC; both quality supported); verifier PASS 6/6; new attempts 12; ledger 1,490/2000 (remaining 510).

Fresh data seed 2026124700, model seeds 2026124701–4703; task [0.5u²,0.5uv,0.5u³], horizon6, 6000 updates, batch32, CPU single thread. 4 models ×3 seeds =12 runs, all `ok`.

| Model | Test pass | Median final test mean NMSE | Params | Analytic MAC/ex | Median CPU s |
|---|---:|---:|---:|---:|---:|
| ARC_N14 | 3/3 | 0.0001266 | 308 | 1,176 | 3.297 |
| ARC_N28 | 3/3 | 0.0001096 | 1,008 | 4,704 | 4.078 |
| SELECTIVE_SSM_D16 | 0/3 | 0.04325 | 113 | 720 | 10.109 |
| RWKV_STYLE_D16 | 0/3 | 0.06156 | 129 | 720 | 9.063 |

- Baselines are deliberately minimal untuned 16-unit recurrences: selective diagonal SSM `h_t=g_t h_{t-1}+(1-g_t) SiLU(Linear(2→16)x)` with `g_t=exp(-softplus(Linear(2→16)x))`; RWKV-style `h_t=d h_{t-1}+sigmoid(Linear(2→16)x)⊙SiLU(Linear(2→16)x)` with learned per-channel `d=sigmoid(w)`. Assertion: neither implements full Mamba/RWKV blocks (no conv/MLP/chunking); both failed the gate at all seeds. At those tiny sizes they are numerically faster in MAC count but not necessarily in wall/CPU.
- Matched prereg criteria ARC_N14 vs each baseline: quality supported (3/3≥0/3 and median NMSE lower) for both SSM and RWKV; parameter/MAC efficiency NOT_SUPPORTED for both since ARC_N14 params 308 > 113/129 and analytic MAC 1,176 > 720. Overall quality supported, overall param/MAC efficiency NOT_SUPPORTED.
- R17 cross-width descriptive ratio ARC_N28/ARC_N14 median test mean = 0.8657 (descriptive only).
- Verifier PASS 6/6: pre-run 8 hashes + dataset SHA `03e773cb27b5e1fd1372dcbb84f472561fb8edfcb44562e0158ff72503c1ed03`, 25-file archive/272,691 bytes full hash, 12-run grid/records, numpy/PyTorch checkpoint replay max abs diff 0 (within 1e-6), verdict/ledger recomputed. No script/verifier failure occurred.
- Textual erratum: frozen prereg line24 has a drafting typo in SSM notation `Linear(2,1? no: 2→16)`; frozen experiment code/config implement `Linear(2→16)` and no model/data/threshold/verdict changed. Frozen prereg was not edited; clarification saved at `experiments/h15_extra_arch_v1/prereg_erratum.txt`.
- Limits: one synthetic task, 3 fresh seeds, two minimal untuned 16-unit recurrence baselines (not full Mamba/RWKV), ARC widths 14/28 only, CPU timing NumPy-vs-PyTorch confounded; no language, GPU/FLOP matching, or broad H15/R16/R17/R17 scaling-law/final-target claim. Positive quality comparison is only against these specific minimal baselines.
