# H06/R05/R12 per-step state-series instrumentation v1 - result report

Date: 2026-12-19 (Asia/Tokyo). Prereg: `../preregistration/H06_PERSTEP_V1.md`; experiment: `../experiments/h06_perstep_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** **`H06_PERSTEP_PREDICTOR_NOT_FOUND_EXPLORATORY`**. Ten seeds of JOINT_10K with fingerprints every 100 updates; the preregistered step-1,000 features (sv1, sv4, trace, probe output norm, loss) yield LOO Spearman .442 and R^2 +.271 (criterion Spearman >= .7). Strict both-val 7/10, epsilon .02 9/10; medians A .0035019/B .0013934/combined .0024567; cosAB .212. Parallel replay-based verifier v5 PASS 6/6 max diff 0.

- Interpretation: the richest state-series instrument still fails to rank-predict outcomes; seed variance remains unexplained by all instruments tried. Positive R^2 with low Spearman suggests magnitude captured but not ordering at n=10.
- Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.
