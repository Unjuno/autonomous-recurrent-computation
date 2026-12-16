# H10/R11 rule-consistency regularization vs state-aligned JEPA v3

Status: **COMPLETE — `H10_RULE_QUALITY_PRESERVED`, `H10_RULE_AGREEMENT_NOT_IMPROVED`, primary `H10_RULE_CONSISTENCY_NOT_SUPPORTED`; verifier PASS 6/6.** New learning attempts **9**; ledger **1,769/2000** (remaining 231).

Fresh data seed2026126000, model seeds2026126001–6003; same two-view quadratic proxy (views (u,v)/(v,u), local targets [0.5u²,0.5v²,0.5uv]), ArcJEPA2Net width14 pred_hidden16 horizon6 EMA tau0.99, 5000 updates batch64 lr0.003 CPU single thread; 3 arms×3 seeds=9 runs all `ok`: SUPERVISED (task loss), JEPA_EMA (task+0.1 EMA latent predictor), RULE_EQUIV (task+0.5·mean((oB−P oA)²) with P swapping outputs0/1).

Medians:
- SUPERVISED: NMSE .00012896 pass3/3, CKA .927, swap-equivariance error .0001993, algebraic error .0008683.
- JEPA_EMA: NMSE .00024117 pass3/3, CKA .9767, swap .0003801, alg .0015102.
- RULE_EQUIV: NMSE **.00011287** pass3/3, CKA .865, swap .0003186 (worse), alg **.0005657** (better).

Criteria: quality preserved true (RULE_EQUIV pass3≥3, median NMSE .000113≤.000129); rule agreement improved false because swap-equivariance error .000319 > .000199 even though algebraic error improved → primary `H10_RULE_CONSISTENCY_NOT_SUPPORTED`. Nuance: rule-equivalence penalty helped task NMSE and algebraic identity `o0·o1=o2²` but worsened cross-view swap equivariance; JEPA_EMA again raised CKA without improving task/rule errors. Verifier PASS 6/6 (8 pre-run hashes+dataset SHA `b71b04cb…`, 19-file archive/152,472 bytes, 9 runs, quality/rule/CKA replay max diff0, verdict/ledger). Limits: tiny fixed-phi quadratic proxy, 3 seeds, one width/lambda, CPU only; no language/KV-cache/circuit-sharing/theorem or broad H10/R11/final-target claim.
