# H10/R11 ARC-based JEPA latent-prediction v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered minimal ARC-style JEPA study. Bounded new learning attempts:
**6** (2 arms × 3 fresh seeds); ledger 1,373 -> **1,379/2,000** (remaining 621).

## Scope

Stronger than the prior MLP proxy: use a dense recurrent ARC-style state
model (width 14, fixed bounded piecewise-quadratic phi, h0 from one-shot input
(u,v), 6 synchronous updates, fixed readout `(h[12]-h[13])/sqrt(2)` at steps
2/4/6) and test whether a JEPA-style stop-gradient predictor between paired
input views (u,v) and (v,u) improves learning of the shared quadratic basis
tasks [0.5u², 0.5v², 0.5uv] (same formula on each view's local coordinates).
This is a tiny synthetic proxy; not language, not circuit sharing, and latent
alignment is not computation-rule proof.

## Frozen design

- Fresh data seed `2026123600`; model seeds `2026123601..3603`; uniform[-1,1]²
  train/val/test 2048/512/1024; batch64, 5000 updates, Adam lr0.003, clip1.0,
  CPU single thread; validation every 500. Model: W 14×14 dense trainable
  (196 params), fixed phi (safe-clamped arc/core piecewise quadratic in torch),
  no bias; optional JEPA predictor 14→16→14 tanh MLP (separate aux params).
- Arms: `SUPERVISED` task loss only on both views; `JEPA_AUX` task loss plus
  lambda=1.0 × 0.5*[mean over steps 1..6 of MSE(P(h_A_t), stopgrad(h_B_t)) +
  reverse]. Targets on each view are computed from that view's local (u,v).
  train-variance invvar; gate all 6 view-output NMSEs <=0.01; final test on
  independent test x and T(x).
- Diagnostics: final-state linear CKA between h_A and h_B; JEPA prediction MSE
  on test (using P). **Verdict:** `H10_ARC_JEPA_SUPPORTED` iff JEPA_AUX final
  test pass count >= SUPERVISED pass count AND JEPA_AUX median mean test NMSE
  <= SUPERVISED median; else `H10_ARC_JEPA_NOT_SUPPORTED`. Report CKA/pred MSE
  descriptively; no threshold changes after outcomes.

## Limits

Two quadratic tasks/one synthetic dataset/3 fresh seeds/one small width;
JEPA predictor is auxiliary; no ARC kernel-v1 spline (fixed phi only), no
language, vocabulary, KV-cache baseline, capacity bound, circuit-sharing or
broad H10/R11/final-target claim. Any follow-up is a new preregistered version
within remaining 621/2,000 attempts.

## Artifacts

`src/h10arc_freeze.py`, `src/h10_arc_model.py`, `src/h10arc_runner.py`,
`src/h10arc_archive_manifest.py`, `src/h10arc_verify.py`,
config `configs/h10_arc_jepa_v1.json`,
`experiments/h10_arc_jepa_v1/`, `reports/H10_ARC_JEPA_V1.md`.
