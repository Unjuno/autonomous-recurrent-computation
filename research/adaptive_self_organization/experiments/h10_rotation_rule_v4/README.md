# H10/R11 rotation-equivariant quadratic rule-consistency intervention v4

Status: **COMPLETE — `H10_ROTATION_RULE_CONSISTENCY_NOT_SUPPORTED`; exploratory combined `H10_ROTATION_JEPA_RULE_CONSISTENCY_NOT_SUPPORTED`; independent verifier PASS 6/6.** New learning attempts **12**; ledger **1,901/2,000** (remaining 99).

Fresh data seed 2026126500, model seeds 2026126501–6503. Raw inputs (u,v) uniform[-1,1]^2, train2048/validation512/test1024. Targets at readout times 2/4/6: `y1=0.25(u²−v²)`, `y2=0.5uv`, `y3=0.25(u²+v²)`. View A=(u,v), view B=90° rotation `(-v,u)`. Exact rule transforms as `T(y1,y2,y3)=(−y1,−y2,+y3)` and satisfies Pythagorean identity `y1²+y2²−y3²=0`. Reused frozen `ArcJEPA2Net` width14/pred_hidden16/horizon6/EMA tau0.99, 5000 updates, batch64, Adam lr0.003, clip1.0, CPU single thread; both views trained. 4 arms ×3 seeds=12 runs all `ok`, all test pass 3/3.

- `SUPERVISED`: task MSE both views only.
- `JEPA_EMA`: task MSE +0.1×EMA-target latent prediction MSE across views.
- `ROT_EQUIV`: task MSE +0.5×output rotation-equivariance penalty `mean((oB−T(oA))²)` — primary test arm.
- `ROT_JEPA`: task MSE +0.5×rotation penalty +0.1×EMA-JEPA prediction — exploratory combination.

## Results (medians over 3 seeds; all arms validation/test pass 3/3)

| Arm | Median test mean NMSE | Latent CKA | Rotation error | Algebraic identity error | JEPA pred MSE | CPU s |
|---|---:|---:|---:|---:|---:|---:|
| SUPERVISED | **0.00013986** | 0.108 | **0.00021697** | 0.000075786 | 0.05519 | 23.09 |
| JEPA_EMA | 0.00032237 | **0.5177** | 0.00074490 | 0.00026930 | 0.02856 | 40.00 |
| ROT_EQUIV | 0.00017266 | 0.1913 | 0.00031954 | **0.000059396** | 0.04830 | 23.02 |
| ROT_JEPA | 0.00012505 | 0.2365 | 0.00019616 | 0.000098879 | **0.02166** | 40.55 |

- **Primary ROT_EQUIV vs SUPERVISED:** quality preserved? **No** (test pass 3/3=3/3 but median NMSE 0.00017266 > 0.00013986); rotation equivariance improved? **No** (0.00031954 > 0.00021697); algebraic identity improved? **Yes** (0.000059396 < 0.000075786). All three required → `H10_ROTATION_RULE_CONSISTENCY_NOT_SUPPORTED`; verdict labels `H10_ROTATION_RULE_QUALITY_NOT_PRESERVED`, `H10_ROTATION_EQUIVARIANCE_NOT_IMPROVED`, `H10_ROTATION_ALGEBRAIC_IDENTITY_IMPROVED`.
- **Exploratory ROT_JEPA vs SUPERVISED:** quality preserved? **Yes** (0.00012505 ≤ 0.00013986, 3/3); rotation improved? **Yes** (0.00019616 < 0.00021697); algebraic identity improved? **No** (0.000098879 > 0.000075786) → `H10_ROTATION_JEPA_RULE_CONSISTENCY_NOT_SUPPORTED`. Combining penalties improved task NMSE and rotation error but did not improve the algebraic identity, while ROT_EQUIV alone improved only algebraic identity.
- JEPA_EMA had highest latent CKA 0.518 vs SUPERVISED 0.108, but worst task NMSE, rotation error, and algebraic identity error, and lower JEPA prediction MSE 0.0286; again a state-alignment vs rule-agreement dissociation: better cross-view latent alignment did not imply better output-rule consistency. ROT_JEPA achieved the lowest JEPA prediction MSE 0.0217 and best NMSE 0.00012505, yet algebraic identity error remained worse than supervision.
- All task NMSE values are far below gate 0.01; quality criterion is relative to SUPERVISED median, so ROT_EQUIV's absolute task quality remains good but relative preservation failed. No arm improved both rule metrics with quality preserved.
- Model params: W 196 + predictor 478 = 674 total; CPU difference supervised/ROT_EQUIV ~23 s vs JEPA arms ~40–41 s, single-thread CPU only.

## Verification and limits

Independent verifier `h10rot_verify.py`: **PASS 6/6**. Pre-run manifest 8 text files + dataset raw SHA256 `c77afb25113c4e9f0588d9e1f3b5641f0b73bcb140b645892a5f0bf31c0897bf`; archive 25 files / 184,706 bytes full-hash checked (data1, records12, checkpoints12); 12-run grid all `ok`; checkpoint replay reproduces test/validation NMSE, rotation error, algebraic identity error, latent CKA and JEPA prediction MSE with max abs diff 0; verdicts/criteria/ledger (12 new, cumulative 1,901/2,000) recomputed. Limits: tiny fixed-phi quadratic two-view 90° rotation proxy, width14, one λ_equiv=0.5 and λ_jepa=0.1, 4 arms×3 fresh seeds, CPU only; output rotation/Pythagorean proxies and latent CKA only; no language/KV-cache/circuit-sharing/theorem or broad H10/R11/final-target claim.
