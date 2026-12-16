# H10/R11 ARC-style JEPA with EMA target and VICReg regularization v2 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered minimal ARC-style JEPA variant study. Bounded new learning
attempts **9** (3 arms × 3 fresh seeds); ledger 1,490 -> **1,499/2,000**
(remaining 501).

## Scope

Prior `h10_arc_jepa_v1` used an online stop-gradient predictor with lambda=1.0
and found latent alignment improved but downstream task NMSE worsened
(`H10_ARC_JEPA_NOT_SUPPORTED`). This v2 tests a more JEPA-standard variant:
slow EMA target encoder plus predictor, optionally with VICReg-style
variance/covariance regularization, on the same tiny quadratic two-view proxy.
Not language, not KV-cache, not circuit sharing, not a broad H10/R11 claim.

## Frozen design

- Fresh data seed `2026124800`; model seeds `2026124801..4803`; uniform[-1,1]²
  train 2048 / validation 512 / test 1024; views `(u,v)` and `(v,u)`; local
  targets on each view `[0.5u²,0.5v²,0.5uv]`; batch64, 5000 updates, Adam
  lr0.003, clip1.0, CPU single thread; validation every 500.
- Model `ArcJEPA2Net`: dense trainable W 14×14 (196 params), fixed bounded
  piecewise-quadratic phi, h0 from one-shot 0.5u/0.5v, 6 synchronous steps,
  fixed readout `(h[12]-h[13])/sqrt(2)` at steps 2/4/6 (outputs 3 per view,
  6 total across views). Aux predictor MLP 14→16→14 tanh (478 params).
  `W_target` is an EMA buffer initialized from W (`ema_tau=0.99`), updated
  after each optimizer step: `W_target <- 0.99*W_target + 0.01*W.detach()`;
  target-encoder forward runs under `no_grad`.
- Arms (3×3=9 runs):
  - `SUPERVISED`: task loss only; predictor and EMA buffer are present in the
    architecture/checkpoint for comparability but not used in the loss.
  - `JEPA_EMA`: task loss + `lambda=0.1` × mean over all 6 steps and both
    directions of predictor MSE `pred(h_online_viewA_t)` vs stop-grad EMA
    target state of viewB, and reverse.
  - `JEPA_EMA_VICREG`: `JEPA_EMA` loss plus VICReg-style terms on online
    states across both views/all 6 steps: `mu_var=0.05 * mean(relu(1 -
    std(z, dim=0)))` + `mu_cov=0.01 * sum_{i!=j} cov(z)_{ij}^2 / width`.
  Task loss is unweighted mean MSE over both views ×3 outputs (same as v1);
  final NMSE metrics use train-variance inverse-variance normalization as v1
  and gate all 6 view-output NMSEs <=0.01. Final test on independent test x
  and T(x).
- Diagnostics: final-state linear CKA between online view A/B states at step6
  on test; `jepa_prediction_mse` = mean over 6 steps and both directions of
  online predictor MSE vs opposite online states (no detach), as v1.
- Pre-run manifest hashes prereg/config/scripts/dataset; checkpoints/records
  external with archive manifest; independent verifier replays all metrics
  (tolerance 1e-6), hashes, verdicts/ledger.
- **Verdicts:** `H10_ARC_JEPA_EMA_SUPPORTED` iff JEPA_EMA final test pass
  count >= SUPERVISED pass count AND JEPA_EMA median mean final test NMSE <=
  SUPERVISED median; same rule for `H10_ARC_JEPA_EMA_VICREG_SUPPORTED` vs
  SUPERVISED. Primary `H10_ARC_JEPA_V2_SUPPORTED` iff
  `JEPA_EMA_VICREG` meets that criterion; report all arms/CKA/pred MSE; no
  threshold changes after outcomes.

## Limits

Tiny fixed-phi quadratic two-view proxy, 3 fresh seeds, one small width14,
one EMA/VICReg hyperparameter setting, CPU only; no kernel-v1 spline, language,
vocabulary, KV-cache baseline, capacity bound, circuit sharing or broad
H10/R11/final-target claim. Latent alignment/CKA is not computation-rule
proof. Remaining 501/2000 attempts.

## Artifacts

`src/h10_arc_jepa_v2_model.py`, `src/h10v2_freeze.py`, `src/h10v2_runner.py`,
`src/h10v2_archive_manifest.py`, `src/h10v2_verify.py`,
config `configs/h10_arc_jepa_v2.json`, `experiments/h10_arc_jepa_v2/`,
`reports/H10_ARC_JEPA_V2.md`.
