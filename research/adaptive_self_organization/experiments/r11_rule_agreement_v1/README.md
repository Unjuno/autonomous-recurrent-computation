# R11 state-agreement vs computation-rule-agreement analysis v1

Status: **COMPLETE — `R11_STATE_RULE_DISSOCIATION_SUPPORTED` (narrow); verifier PASS 4/4.** Zero new learning attempts; ledger remains **1,625/2000** (remaining 375).

Zero-learning reanalysis of all 15 frozen checkpoints/records from h10_arc_jepa_v1 (6; SUPERVISED, JEPA_AUX ×3 seeds) and h10_arc_jepa_v2 (9; SUPERVISED, JEPA_EMA, JEPA_EMA_VICREG ×3 seeds); source dataset and all checkpoint/record hashes verified; test views (u,v)/(v,u), local targets [0.5u²,0.5v²,0.5uv]. New output-level rule metrics: `swap_equivariance_error` = normalized error between oB and P oA (P swaps outputs0/1; mathematically f_B=P f_A), and `algebraic_identity_error` = normalized error of o0·o1=o2² (denominator train var(y0*y1)). Latent CKA recomputed.

Medians:
- v2 SUPERVISED: test NMSE 9.669e-5 pass3/3, CKA 0.594, swap_err 0.0001301, alg_err 0.0004142.
- v2 JEPA_EMA: NMSE 1.465e-4 pass3/3, CKA **0.968**, swap_err 0.0002370 (worse), alg_err 0.0009985 (worse).
- v2 JEPA_EMA_VICREG: NMSE 0.01704 pass0/3, CKA 0.900, swap_err 0.03174, alg_err 0.04953.
- v1 SUPERVISED: NMSE 1.103e-4 pass3/3, CKA 0.539, swap_err 0.0001893, alg_err 0.0004028.
- v1 JEPA_AUX: NMSE 2.413e-4 pass3/3, CKA **0.962**, swap_err 0.0003535, alg_err 0.001048.

Primary prereg comparison (v2 JEPA_EMA vs SUPERVISED): state_alignment_improved true (CKA .968>.594); rule_agreement_improved false (both swap error and algebraic error higher) → **`R11_STATE_RULE_DISSOCIATION_SUPPORTED`**. Verifier PASS 4/4 (6-file manifest, source dataset/checkpoint/record hashes, per-seed/median metric replay max diff 0, verdict/ledger recomputed). Limits: 15 tiny fixed-phi quadratic two-view checkpoints, output-level functional identity proxies only; no natural language/KV cache/circuit sharing/new learning/theorem or broad H10/R11/final-target claim.
