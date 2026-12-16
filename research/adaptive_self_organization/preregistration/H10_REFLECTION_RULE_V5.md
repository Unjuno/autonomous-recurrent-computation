# H10/R11 reflection-equivariant cubic-harmonic rule consistency and temporal EMA-JEPA v5 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded pilot using the final **12** learning attempts (4 arms ×
3 fresh seeds); ledger 1,988 -> **2,000/2,000** (remaining 0).

## Scope and novelty

Prior v3 used coordinate swap with quadratic outputs; v4 used 90-degree
rotation with quadratic/Pythagorean outputs and cross-view EMA-JEPA. This v5
uses a new **reflection group action** on a **cubic harmonic / radial rule**
and introduces **within-trajectory temporal EMA-JEPA prediction** (predicting
next hidden state from current state) instead of only cross-view latent
prediction. Still a tiny fixed-phi two-view proxy; not a theorem, language,
circuit-sharing or broad H10/R11/final-target verification.

## Frozen task and rule

- Fresh data seed `2026126900`; fresh model seeds `2026126901..6903`. Raw
  inputs `(u,v)` i.i.d. uniform[-1,1]^2: train2048, validation512, test1024.
  Dataset raw SHA256 in pre-run manifest.
- Targets at readout times2/4/6 (three outputs):
  `y1=0.25*(u³−3u v²)`, `y2=0.25*(3u² v−v³)`,
  `y3=0.25*(u²+v²)`.
- View A=(u,v); view B is reflection `R(u,v)=(u,−v)`. Exact rule transforms
  as `T(y1,y2,y3)=(y1,−y2,y3)` and satisfies the cubic/radial identity
  `y1²+y2²−4 y3³=0`.
- Quality NMSE uses per-output variance normalization from training view A
  (reflection preserves output marginal distributions of each coordinate);
  gate all six view-output NMSE values ≤0.01; test pass requires all six.
- Metrics: median final test mean NMSE over six view-output values; latent
  CKA between final hidden states of views A/B on test; reflection-equivariance
  error `mean(mean((oB−T(oA))²,axis=0)*invvar)`; algebraic-identity error
  using residual `r(o)=o1²+o2²−4 o3³`, normalized by
  `denom=mean((yA1²+yA2²+4 yA3³)²)` on train view A; temporal JEPA prediction
  MSE = mean squared error `pred(h_t) -> EMA_target(h_{t+1})` over t=0..4 and
  both views on test.

## Frozen model and arms

- Reuse frozen `ArcJEPA2Net` (`src/h10_arc_jepa_v2_model.py`): width14,
  pred_hidden16, horizon6, EMA tau0.99, 5000 updates, batch64, Adam lr0.003,
  clip1.0, CPU single thread; both views A/B trained jointly.
- Four arms ×3 fresh seeds =12 runs:
  - `SUPERVISED`: task MSE on both views only.
  - `TEMPORAL_EMA`: task MSE +0.1×within-trajectory temporal EMA-JEPA loss:
    for each of both views, mean over t=0..4 of
    `MSE(pred(h_t), EMA_target(h_{t+1}))`.
  - `RULE_EQUIV`: task MSE +0.5×output reflection-equivariance penalty
    `mean((oB−T(oA))²)` (primary test arm).
  - `RULE_TEMPORAL`: task MSE +0.5×reflection penalty +0.1×temporal EMA-JEPA
    (exploratory combined arm).
- Pre-run manifest hashes prereg/config/scripts/model/kernel/core/dataset;
  checkpoints/records external with archive manifest; independent verifier
  replays all12 checkpoints, task NMSE, reflection/algebraic metrics, latent
  CKA, temporal JEPA prediction MSE, verdicts and ledger.
- **Primary verdict (fixed):** compare `RULE_EQUIV` vs `SUPERVISED`.
  `quality_preserved` true iff RULE_EQUIV test pass count ≥ SUPERVISED and
  RULE_EQUIV median final mean test NMSE ≤ SUPERVISED median;
  `reflection_equivariance_improved` true iff RULE_EQUIV median reflection
  error < SUPERVISED median; `algebraic_identity_improved` true iff RULE_EQUIV
  median algebraic identity error < SUPERVISED median. Primary
  `H10_REFLECTION_RULE_CONSISTENCY_SUPPORTED` iff all three true; else
  `H10_REFLECTION_RULE_CONSISTENCY_NOT_SUPPORTED`.
- **Exploratory secondary (reported, does not alter primary):** same three
  comparisons and verdict for `RULE_TEMPORAL` vs `SUPERVISED`; all-arm medians
  for latent CKA and temporal JEPA prediction MSE. No thresholds changed.

## Limits

Tiny fixed-phi cubic/radial reflection proxy, width14, one lambda_equiv0.5 and
lambda_jepa0.1, 4 arms×3 fresh seeds, CPU only; output reflection/cubic
identity proxies, latent CKA and temporal state-prediction MSE only; no
language/KV-cache/circuit-sharing/theorem or broad H10/R11/final-target claim.
Uses remaining 12/2000 attempts.

## Artifacts

`src/h10ref_freeze.py`, `src/h10ref_runner.py`,
`src/h10ref_archive_manifest.py`, `src/h10ref_verify.py`,
config `configs/h10_reflection_rule_v5.json`,
`experiments/h10_reflection_rule_v5/`,
`reports/H10_REFLECTION_RULE_V5.md`.
