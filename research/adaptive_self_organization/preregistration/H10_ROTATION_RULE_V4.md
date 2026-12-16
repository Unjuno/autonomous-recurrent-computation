# H10/R11 rotation-equivariant quadratic rule-consistency intervention v4 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered bounded pilot. Bounded new learning attempts **12** (4 arms × 3
fresh seeds); ledger 1,889 -> **1,901/2,000** (remaining 99).

## Scope and change from prior rule-consistency v3

Prior v3 used a coordinate-swap two-view quadratic proxy. This study uses a
different **90-degree rotation group action** on 2D inputs and an invariant
quadratic/Pythagorean output rule, with fresh dataset and model seeds. It tests
whether explicit output rotation-equivariance regularization or EMA-JEPA latent
prediction improves output-rule agreement without hurting task quality. Still a
tiny fixed-phi proxy; not a theorem, language, circuit-sharing or broad H10/R11
verification.

## Frozen task and rule

- Fresh data seed `2026126500`; fresh model seeds `2026126501..6503`. Raw inputs
  `(u,v)` i.i.d. uniform[-1,1]^2: train2048, validation512, test1024. Dataset
  raw SHA256 in pre-run manifest.
- Targets at active readout times2/4/6:
  `y1 = 0.25*(u²−v²)`, `y2 = 0.5*u*v`, `y3 = 0.25*(u²+v²)`.
- View A is `(u,v)`; view B is 90-degree rotation `R(u,v)=(-v,u)`. Under this
  rotation the exact rule transforms as `T(y1,y2,y3)=(-y1,-y2,+y3)`, and the
  outputs obey the Pythagorean identity `y1²+y2²−y3²=0`.
- Quality NMSE uses per-output variance normalization from training view A
  (rotation preserves the marginal distribution of each output); gate all six
  view-output NMSE values ≤0.01. Test pass requires all six ≤0.01.
- Metrics: median final test mean NMSE over six view-output values; latent CKA
  between final hidden states of views A/B on test; rotation-equivariance error
  `mean(mean((oB - T(oA))², axis=0) * invvar)`; algebraic-identity error using
  residual `r(o)=o1²+o2²−o3²`, normalized by
  `denom=mean((sum_i yA_i²)²)` on train view A.

## Frozen model and arms

- Reuse frozen `ArcJEPA2Net` (`src/h10_arc_jepa_v2_model.py`): width14,
  pred_hidden16, horizon6, EMA tau0.99, 5000 updates, batch64, Adam lr0.003,
  clip1.0, CPU single thread; both views A and B trained jointly.
- Four arms ×3 fresh seeds =12 runs:
  - `SUPERVISED`: task MSE on both views only.
  - `JEPA_EMA`: task MSE + 0.1×EMA-target latent prediction MSE across views
    (same sign/settings as prior v2/v3).
  - `ROT_EQUIV`: task MSE + 0.5×output rotation-equivariance penalty
    `mean((oB − T(oA))²)`.
  - `ROT_JEPA`: task MSE + 0.5×rotation penalty + 0.1×EMA-JEPA prediction.
- Pre-run manifest hashes prereg/config/scripts/model/kernel/core/dataset;
  checkpoints/records external with archive manifest; independent verifier
  replays all12 checkpoints, task NMSE, rotation/algebraic metrics, latent CKA,
  JEPA prediction MSE, verdicts and ledger.
- **Primary verdict (fixed):** compare `ROT_EQUIV` vs `SUPERVISED`.
  `quality_preserved` true iff ROT_EQUIV test pass count ≥ SUPERVISED and
  ROT_EQUIV median final test mean NMSE ≤ SUPERVISED median.
  `rotation_equivariance_improved` true iff ROT_EQUIV median rotation error <
  SUPERVISED median. `algebraic_identity_improved` true iff ROT_EQUIV median
  algebraic identity error < SUPERVISED median. Primary
  `H10_ROTATION_RULE_CONSISTENCY_SUPPORTED` iff all three true; else
  `H10_ROTATION_RULE_CONSISTENCY_NOT_SUPPORTED`.
- **Exploratory secondary (reported, does not alter primary):** same three
  comparisons and verdicts for `ROT_JEPA` vs `SUPERVISED`, plus all-arm medians
  for latent CKA and JEPA prediction MSE. No thresholds changed after outcomes.

## Limits

Tiny fixed-phi quadratic two-view rotation proxy, width14, one lambda_equiv0.5
and lambda_jepa0.1, 4 arms×3 fresh seeds, CPU only; output rotation/algebraic
proxies and latent CKA only; no language, KV-cache, circuit sharing, theorem,
real-scale H10/R11 or final-target claim. Remaining99/2000 attempts.

## Artifacts

`src/h10rot_freeze.py`, `src/h10rot_runner.py`,
`src/h10rot_archive_manifest.py`, `src/h10rot_verify.py`,
config `configs/h10_rotation_rule_v4.json`,
`experiments/h10_rotation_rule_v4/`, `reports/H10_ROTATION_RULE_V4.md`.
