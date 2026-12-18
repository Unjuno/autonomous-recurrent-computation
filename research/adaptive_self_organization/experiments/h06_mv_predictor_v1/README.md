# H06/R05/R12 multivariate predictor over recorded diagnostics v1 (zero-learning)

Status: **COMPLETE (zero new learning) — `H06_MV_PREDICTOR_NOT_SUPPORTED_EXPLORATORY`: a ridge predictor (lambda=1.0) over the 17 v17 features does not generalize across the 10 seeds under leave-one-out CV (LOO Spearman −.139, LOO R² −1.100). Source records are the 10 frozen `h06_finer_diagnostics_v1` records (all SHA256-hashed in `h06mv_manifest.json`); independent verifier PASS 5/5 recomputing features, LOO predictions, metrics, univariate rhos, criteria and verdict. No training, no new external archive; cumulative ledger unchanged at 2,780.**

- Source: `~/ARC_Library/ARC_AOS_h06_finer_diagnostics_v1/records/*.json` (10).
- Features (17, as v17): early gradient cosine, validation losses, loss-series statistics (max/variance/spike timing/autocorrelation/final slope), subspace principal angles/projections and sharpness proxies at steps 500/1,000.
- Target: final combined test error. Standardized features, ridge lambda=1.0, leave-one-out CV.
- Results: `loo_spearman = −.1394`, `loo_r2 = −1.1004`; criteria `spearman_ge_0.7=false`, `r2_gt_0=false`; verdict NOT_SUPPORTED.
- **Interpretation:** with n=10 and 17 correlated features, a multivariate linear predictor overfits and does not generalize; this is consistent with the univariate finding that no single feature predicts, and it does not rescue the seed-variance question. More seeds (or a lower-dimensional preregistered feature subset) would be needed to make multivariate analysis meaningful. Exploratory only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.
- Artifacts: `analysis.json`, `h06mv_manifest.json`, `verification.json`; scripts `src/h06mv_runner.py`, `src/h06mv_verify.py`; prereg `preregistration/H06_MULTIVARIATE_PREDICTOR_V1.md`.
