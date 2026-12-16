# R11 state-agreement vs computation-rule-agreement analysis v1 — zero-learning preregistration

Status: fixed before running this analysis. Date 2026-12-16 Asia/Tokyo.
Zero new learning attempts; ledger remains 1,625/2,000 (remaining 375).
H10/R11 v1 and v2 improved latent state alignment (CKA) with JEPA objectives
but not downstream task quality. This study directly tests whether state
agreement is dissociated from **computation-rule agreement** on the frozen
checkpoints, using output-level functional identities of the quadratic rule.

## Frozen inputs and definitions

- Re-analyze all 15 frozen checkpoints/records from the two ARC-JEPA studies:
  `h10_arc_jepa_v1` (6: SUPERVISED, JEPA_AUX ×3 seeds; external archive
  `~/ARC_Library/ARC_AOS_h10_arc_jepa_v1`) and `h10_arc_jepa_v2` (9:
  SUPERVISED, JEPA_EMA, JEPA_EMA_VICREG ×3 seeds; external archive
  `~/ARC_Library/ARC_AOS_h10_arc_jepa_v2`). Verify every source dataset and
  checkpoint/record SHA256 against the source pre-run/archive manifests; use
  their frozen test splits and train-target inverse-variance normalization.
- For each checkpoint, run its frozen model on test view A `x=(u,v)` and view B
  `T(x)=(v,u)` with local targets `f_A=[0.5u²,0.5v²,0.5uv]`, `f_B=[0.5v²,0.5u²,0.5uv]`;
  states `hA,hB` are final-step hidden states. Compute:
  - `latent_cka`: linear CKA between hA and hB on test (same definition as
    source studies).
  - `swap_equivariance_error`: mean over 3 outputs of
    `mean_i((oB_i - P oA_i)^2)*invvar`, where `P` swaps output coordinates0,1
    and leaves2; mathematically `f_B = P f_A`. Lower is more rule-consistent.
  - `algebraic_identity_error`: target outputs satisfy `f0*f1 = f2²` exactly.
    For each view compute residual `r=o0*o1-o2²`; metric =
    `mean((rA² + rB²)/2) / denom`, where `denom = var_train(y0*y1)` computed
    from concatenated train targets of both views (`ddof=0`). Lower is more
    rule-consistent.
  - `task_test_nmse` and `task_test_pass` replay the frozen final test metric
    (6 view-outputs, gate0.01) and are checked against source records.
- Pre-run manifest hashes prereg/config/script/freeze/verify and unchanged
  `arc/core.py`; source dataset/checkpoint/record hashes verified against
  source frozen manifests; independent verifier replays all 15 checkpoint
  metrics (tolerance1e-6) and recomputes medians/criteria/verdicts.
- **Primary comparison (fixed):** `h10_arc_jepa_v2` JEPA_EMA vs SUPERVISED
  (same seeds/dataset). Define `state_alignment_improved` iff median
  `latent_cka` JEPA_EMA > median SUPERVISED. Define `rule_agreement_improved`
  iff median `swap_equivariance_error` JEPA_EMA < median SUPERVISED **and**
  median `algebraic_identity_error` JEPA_EMA < median SUPERVISED. Verdict
  `R11_STATE_RULE_DISSOCIATION_SUPPORTED` iff `state_alignment_improved` AND
  `NOT rule_agreement_improved`; else `R11_STATE_RULE_DISSOCIATION_NOT_SUPPORTED`.
  Report v1 (JEPA_AUX vs SUPERVISED), v2 JEPA_EMA_VICREG and all per-seed
  metrics descriptively; no thresholds changed after outcomes.
- A positive dissociation means latent CKA improvement did not come with
  better output rule agreement on these tiny proxies; it does not prove all
  JEPA methods fail or establish computation-rule equivalence. Broad
  H10/R11/final targets remain NOT_VERIFIED.

## Limits

Zero-learning reanalysis of 15 frozen tiny fixed-phi quadratic two-view
checkpoints, 3 seeds each, output-level equivariance/algebraic proxies only;
no natural language, KV cache, circuit sharing, new learning, theorem or
final-target claim. Remaining 375/2000 attempts.

## Artifacts

`src/r11r_freeze.py`, `src/r11r_rule_agreement.py`, `src/r11r_verify.py`,
config `configs/r11_rule_agreement_v1.json`,
`experiments/r11_rule_agreement_v1/`, `reports/R11_RULE_AGREEMENT_V1.md`.
