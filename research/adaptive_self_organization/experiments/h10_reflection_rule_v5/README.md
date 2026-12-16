# H10/R11 reflection-equivariant cubic-harmonic rule consistency and temporal EMA-JEPA v5

Status: **COMPLETE — `H10_REFLECTION_RULE_CONSISTENCY_NOT_SUPPORTED`; exploratory combined `H10_REFLECTION_TEMPORAL_RULE_CONSISTENCY_NOT_SUPPORTED`; all arms failed task quality gate (0/3 val/test pass); independent verifier PASS 6/6.** New learning attempts **12**; ledger **2,000/2,000** (remaining 0).

Fresh data seed 2026126900, model seeds 2026126901–6903. Raw inputs (u,v) uniform[-1,1]^2, train2048/validation512/test1024. Cubic/radial targets at times2/4/6: `y1=0.25(u³−3uv²)`, `y2=0.25(3u²v−v³)`, `y3=0.25(u²+v²)`. View A=(u,v), view B reflection `(u,−v)`. Exact rule transform `T(y)=(y1,−y2,y3)` and cubic/radial identity `y1²+y2²−4y3³=0`. Reused frozen `ArcJEPA2Net` width14/pred_hidden16/horizon6/EMA tau0.99, 5000 updates, batch64, Adam lr0.003, clip1.0, CPU single thread; both views trained. 4 arms ×3 seeds=12 runs all `ok`.

- `SUPERVISED`: task MSE both views only.
- `TEMPORAL_EMA`: task MSE +0.1×within-trajectory temporal EMA-JEPA loss predicting next hidden state from current state over t=0..4 both views.
- `RULE_EQUIV`: task MSE +0.5×output reflection-equivariance penalty `mean((oB−T(oA))²)` (primary).
- `RULE_TEMPORAL`: task MSE +0.5×reflection penalty +0.1×temporal EMA-JEPA (exploratory combined).

## Results (medians over 3 seeds; all arms test/val pass 0/3)

| Arm | Median test mean NMSE | Latent CKA | Reflection error | Algebraic identity error | Temporal JEPA pred MSE | CPU s |
|---|---:|---:|---:|---:|---:|---:|
| SUPERVISED | **0.057505** | **0.922** | 0.073756 | **0.015209** | 0.17422 | 23.22 |
| TEMPORAL_EMA | 0.060067 | 0.338 | 0.058247 | 0.012689 | **0.0002400** | 37.95 |
| RULE_EQUIV | 0.208140 | 0.628 | 0.022965 | 0.045035 | 0.16914 | 23.36 |
| RULE_TEMPORAL | 0.211477 | 0.532 | **0.021792** | 0.048285 | 0.0002721 | 38.02 |

- **Task quality failure across all arms:** gate is all six view-output NMSE≤0.01. No arm met it (0/3 val/test pass); even SUPERVISED median test mean NMSE 0.0575 (far above 0.01). Therefore `quality_preserved` is false for both primary and exploratory criterion.
- **Primary RULE_EQUIV vs SUPERVISED:** quality **NOT preserved** (0.20814 > 0.05751, pass0 vs0); reflection equivariance **improved** (0.02297 < 0.07376); algebraic identity **NOT improved** (0.04504 > 0.01521). All three required → **`H10_REFLECTION_RULE_CONSISTENCY_NOT_SUPPORTED`** (`H10_REFLECTION_RULE_QUALITY_NOT_PRESERVED`, `H10_REFLECTION_EQUIVARIANCE_IMPROVED`, `H10_REFLECTION_ALGEBRAIC_IDENTITY_NOT_IMPROVED`).
- **Exploratory RULE_TEMPORAL vs SUPERVISED:** quality NOT preserved (0.21148 > 0.05751); reflection improved (0.02179 < 0.07376); algebraic identity NOT improved (0.04828 > 0.01521) → **`H10_REFLECTION_TEMPORAL_RULE_CONSISTENCY_NOT_SUPPORTED`**.
- **Temporal JEPA nuance:** TEMPORAL_EMA/TEMPORAL_RULE reduce temporal prediction MSE massively (0.00024/0.00027 vs supervised 0.174) but do not preserve task quality; TEMPORAL_EMA also lowers latent CKA from 0.922 to 0.338 while slightly improving algebraic error, and combined reflection+temporal does not preserve quality either. Reflection penalty improves reflection error by ~3.2–3.4× but degrades task NMSE and algebraic residual; cubic/radial target proved too hard for this fixed width/horizon under 5000 updates.
- Params W196 + predictor478 =674. CPU ~23 s supervised/RULE_EQUIV vs ~38 s temporal-JEPA arms.

## Verification and limits

Independent verifier `h10ref_verify.py`: **PASS 6/6**. Pre-run manifest8 text files + dataset raw SHA256 `645ded59e5e0ac6ce5b0b732c9eaecee121dc46788360fe60a9faadc6a1b1467`; archive25 files /183,750 bytes full-hash checked (data1, records12, checkpoints12); 12-run grid all `ok`; replay quality/reflection/algebraic/CKA/temporal-JEPA metrics max abs diff0; criteria, verdicts and ledger(12 new, cumulative2,000/2,000, remaining0) recomputed. Limits: tiny fixed-phi cubic/radial reflection proxy, width14, one λ_equiv0.5/λ_jepa0.1, 4 arms×3 fresh seeds, CPU only; all arms failed quality gate; output reflection/cubic identity proxies, latent CKA and temporal state-prediction MSE only; no language/KV-cache/circuit-sharing/theorem or broad H10/R11/final-target verification.
