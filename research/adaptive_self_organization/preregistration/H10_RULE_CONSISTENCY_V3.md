# H10/R11 rule-consistency regularization vs state-aligned JEPA v3 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered bounded learning intervention. Bounded new learning attempts
**9** (3 arms × 3 fresh seeds); ledger 1,760 -> **1,769/2,000** (remaining
231).

## Scope

Prior H10 v1/v2 JEPA objectives improved latent CKA but worsened task quality;
zero-learning R11 analysis showed state alignment was dissociated from output
rule agreement on those proxies. This study tests a different intervention:
does an explicit **output rule-consistency (swap-equivariance) regularization**
improve computation-rule agreement while preserving task quality, compared
with SUPERVISED and a state-aligned JEPA_EMA control? Tiny fixed-phi quadratic
two-view proxy only; not natural language/KV-cache/circuit sharing or broad
H10/R11/final-target verification.

## Frozen design

- Fresh data seed `2026126000`; fresh model seeds `2026126001..6003`; model
  `ArcJEPA2Net` width14, pred_hidden16, horizon6, ema_tau0.99 (existing
  `src/h10_arc_jepa_v2_model.py`), two views A=(u,v), B=(v,u), local targets
  `[0.5u²,0.5v²,0.5uv]`; batch64, 5000 updates, Adam lr0.003, clip1.0, CPU
  single thread; validation every500.
- Arms (3×3=9 runs):
  - `SUPERVISED`: task loss only on both views (unweighted mean MSE over two
    views×3 outputs).
  - `JEPA_EMA`: task loss + `lambda_jepa=0.1` × mean over all6 steps/both
    directions of predictor MSE vs stop-grad EMA target states, as v2.
  - `RULE_EQUIV`: task loss + `lambda_equiv=0.5` ×
    `mean((oB - P oA)^2)` where `P` swaps output coordinates0,1 and leaves2
    (exact algebraic identity `f_B=P f_A` of the quadratic rule).
  EMA target update (`tau=0.99`) runs every step as v2 for all arms (unused in
  SUPERVISED/RULE_EQUIV except stored buffer).
- Metrics on frozen test views: per-view task NMSE/pass; `swap_equivariance_error`
  = mean over3 outputs of `mean((oB - P oA)^2)*invvar`; `algebraic_identity_error`
  = mean((rA²+rB²)/2)/denom with `r=o0*o1-o2²`, `denom=var_train(y0*y1)`;
  latent CKA between final states; JEPA prediction MSE diagnostic.
- Pre-run manifest hashes prereg/config/scripts/model/core/dataset;
  checkpoints/records external with archive manifest; independent verifier
  replays all9 checkpoints/task/rule/CKA metrics and selection/verdicts/ledger.
- **Verdicts (fixed):** `H10_RULE_QUALITY_PRESERVED` iff RULE_EQUIV final test
  pass count >= SUPERVISED pass count AND RULE_EQUIV median final mean test
  NMSE <= SUPERVISED median. `H10_RULE_AGREEMENT_IMPROVED` iff RULE_EQUIV
  median swap_equivariance_error < SUPERVISED median AND RULE_EQUIV median
  algebraic_identity_error < SUPERVISED median. Primary
  `H10_RULE_CONSISTENCY_SUPPORTED` iff both hold; else
  `H10_RULE_CONSISTENCY_NOT_SUPPORTED`. Report JEPA_EMA and all metrics
  descriptively; no threshold changes after outcomes.

## Limits

Tiny fixed-phi quadratic two-view proxy, 3 arms×3 fresh seeds, one width14
model and one regularization weight, CPU only; output equivariance/algebraic
proxies only, no language/KV-cache/circuit-sharing/theorem or broad
H10/R11/final-target claim. Negative/positive is specific to this proxy.
Remaining231/2000 attempts.

## Artifacts

`src/h10r3_freeze.py`, `src/h10r3_runner.py`, `src/h10r3_archive_manifest.py`,
`src/h10r3_verify.py`, config `configs/h10_rule_consistency_v3.json`,
`experiments/h10_rule_consistency_v3/`,
`reports/H10_RULE_CONSISTENCY_V3.md`.
