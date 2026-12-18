# H06/R05/R12 init-structure v1 - result report

Date: 2026-12-19 (Asia/Tokyo). Prereg: `../preregistration/H06_INIT_STRUCTURE_V1.md`; experiment: `../experiments/h06_init_structure_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** **`H06_VARIANCE_UNEXPLAINED_EXPLORATORY`**. Two-way decomposition over 3 seeds x 4 spectrum-preserving orientation variants: eta^2 seed = 0.097, eta^2 variant = 0.145, residual = 0.758. Both-val 6/12, epsilon .02 12/12. Parallel replay-based verifier PASS 6/6 max diff 0.

- Interpretation: random orthogonal similarity and readout-pair permutation preserve the spectrum exactly, yet they explain little; most variance is residual. Combined with the factorial study (init eta^2 .861), the initialization effect is specific to individual W0 realizations, not to these coarse orientation classes - so it likely lives in finer directional structure relative to the data/readout. Single replicate cells and n=3 seeds make the decomposition noisy. Toy proxy only; broad H/R targets NOT_VERIFIED.
