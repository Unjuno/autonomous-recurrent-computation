# R11 state-agreement vs computation-rule-agreement analysis v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/R11_RULE_AGREEMENT_V1.md`; experiment: `../experiments/r11_rule_agreement_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `R11_STATE_RULE_DISSOCIATION_SUPPORTED` (narrow); verifier PASS 4/4; new learning attempts 0; ledger 1,625/2000 (remaining 375).

## Inputs and metrics
All 15 frozen checkpoints/records from `h10_arc_jepa_v1` (SUPERVISED/JEPA_AUX ×3 seeds) and `h10_arc_jepa_v2` (SUPERVISED/JEPA_EMA/JEPA_EMA_VICREG ×3 seeds); external archives; source datasets/checkpoint/record hashes verified. Test views `(u,v)` and `(v,u)`, local targets `[0.5u²,0.5v²,0.5uv]`; train-variance invvar. Metrics: latent final-state CKA; `swap_equivariance_error` = mean over outputs of normalized MSE between oB and P·oA (P swaps output0/1; mathematically fB=P fA); `algebraic_identity_error` = normalized MSE of residual `o0·o1−o2²` over both views divided by train variance of y0·y1.

## Medians by arm

| Study / Arm | Test NMSE | Test pass | Latent CKA | Swap equiv. error | Algebraic identity error |
|---|---:|---:|---:|---:|---:|
| v1 SUPERVISED | 1.103e-4 | 3/3 | 0.539 | 0.0001893 | 0.0004028 |
| v1 JEPA_AUX | 2.413e-4 | 3/3 | **0.962** | 0.0003535 | 0.001048 |
| v2 SUPERVISED | 9.669e-5 | 3/3 | 0.594 | 0.0001301 | 0.0004142 |
| v2 JEPA_EMA | 1.465e-4 | 3/3 | **0.968** | 0.0002370 | 0.0009985 |
| v2 JEPA_EMA_VICREG | 0.01704 | 0/3 | 0.900 | 0.03174 | 0.04953 |

- Primary prereg comparison (v2 JEPA_EMA vs SUPERVISED): `state_alignment_improved` true (CKA 0.968>0.594); `rule_agreement_improved` false because **both** swap-equivariance error (0.000237>0.000130) and algebraic-identity error (0.000999>0.000414) are worse. Verdict **`R11_STATE_RULE_DISSOCIATION_SUPPORTED`**.
- Consistent pattern in v1 JEPA_AUX vs SUPERVISED: CKA .962 vs .539 improved, but swap error .000354 vs .000189 and algebraic error .001048 vs .000403 both worsened. JEPA_EMA_VICREG had high CKA .900 but much worse task/rule errors.
- Interpretation: on these tiny quadratic two-view proxies, higher latent state agreement (CKA) does not imply better output computation-rule agreement; JEPA representation alignment is dissociated from functional rule consistency and task quality. Negative evidence against equating state agreement with rule agreement; does not prove all JEPA/PRH methods fail or establish computation-rule equivalence; broad H10/R11/final targets remain NOT_VERIFIED.
- Verifier PASS 4/4: 6-file pre-run manifest hash, source dataset + 15 checkpoint/record hashes, per-seed/median metric replay max abs diff 0, analysis/criteria/verdict/ledger recomputed. No failure occurred.
- Limits: zero-learning reanalysis of 15 tiny fixed-phi quadratic checkpoints, 3 seeds each, output-level identity/equivariance proxies only; no new learning, natural language/KV cache/circuit sharing/theorem or final-target claim.
