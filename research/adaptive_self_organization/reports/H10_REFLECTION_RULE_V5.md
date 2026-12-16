# H10/R11 reflection-equivariant cubic-harmonic rule consistency and temporal EMA-JEPA v5 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/H10_REFLECTION_RULE_V5.md`; experiment: `../experiments/h10_reflection_rule_v5/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H10_REFLECTION_RULE_CONSISTENCY_NOT_SUPPORTED` (primary) and `H10_REFLECTION_TEMPORAL_RULE_CONSISTENCY_NOT_SUPPORTED` (exploratory); all arms failed task gate; independent verifier PASS 6/6; new attempts 12; ledger **2,000/2,000** (remaining 0).

Final bounded study using the remaining 12 attempts. Fresh data seed2026126900, model seeds2026126901–6903. Targets times2/4/6: `y1=.25(u³−3uv²)`, `y2=.25(3u²v−v³)`, `y3=.25(u²+v²)`; view B reflection `(u,−v)`; rule transform `T=(y1,−y2,y3)`; cubic identity `y1²+y2²−4y3³=0`. ArcJEPA2Net width14/pred_hidden16/horizon6/EMA tau.99, 5000 updates, batch64, lr.003, CPU single thread; 4 arms×3 seeds=12 runs all `ok`.

- `SUPERVISED`: task MSE only.
- `TEMPORAL_EMA`: task MSE +0.1×within-trajectory temporal EMA-JEPA `pred(h_t)→EMA_target(h_{t+1})`, t0..4 both views.
- `RULE_EQUIV`: task MSE +0.5×reflection penalty (primary).
- `RULE_TEMPORAL`: task MSE +0.5×reflection +0.1×temporal EMA-JEPA.

## Results (medians over 3 seeds)

| Arm | Val/Test pass | Median test mean NMSE | Latent CKA | Reflection error | Algebraic identity error | Temporal JEPA pred MSE | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|
| SUPERVISED | 0/3 | **0.057505** | **0.922** | 0.073756 | **0.015209** | 0.17422 | 23.22 |
| TEMPORAL_EMA | 0/3 | 0.060067 | 0.338 | 0.058247 | 0.012689 | **0.0002400** | 37.95 |
| RULE_EQUIV | 0/3 | 0.208140 | 0.628 | 0.022965 | 0.045035 | 0.16914 | 23.36 |
| RULE_TEMPORAL | 0/3 | 0.211477 | 0.532 | **0.021792** | 0.048285 | 0.0002721 | 38.02 |

- All arms failed quality gate NMSE≤0.01 (0/3 test pass); supervised median .0575 far above gate. `quality_preserved` false for both comparisons.
- Primary RULE_EQUIV vs SUPERVISED: quality NOT preserved (.20814>.05751); reflection improved (.02297<.07376); algebraic identity NOT improved (.04504>.01521) → `H10_REFLECTION_RULE_CONSISTENCY_NOT_SUPPORTED` (`H10_REFLECTION_RULE_QUALITY_NOT_PRESERVED`, `H10_REFLECTION_EQUIVARIANCE_IMPROVED`, `H10_REFLECTION_ALGEBRAIC_IDENTITY_NOT_IMPROVED`).
- Exploratory RULE_TEMPORAL: quality NOT preserved (.21148>.05751); reflection improved (.02179<.07376); algebraic NOT improved (.04828>.01521) → `H10_REFLECTION_TEMPORAL_RULE_CONSISTENCY_NOT_SUPPORTED`.
- Temporal EMA cuts temporal state-prediction MSE from .174 to .00024/.00027 but does not improve task quality; TEMPORAL_EMA CKA drops .922→.338 while algebraic error slightly improves, and combined penalty does not rescue quality. Reflection penalty cuts reflection error ~3.2× at cost of task NMSE/algebraic residual. Cubic harmonic/radial target was too difficult for this width/horizon/update budget; result preserved negative.
- Params W196+pred478=674. Limits: tiny fixed-phi cubic/radial reflection proxy, one λ_equiv0.5/λ_jepa0.1, 4 arms×3 fresh seeds, CPU only; output/time-latent proxies only; no language/KV-cache/circuit-sharing/theorem or broad H10/R11/final-target claim.

## Verification and artifacts

- Independent verifier `src/h10ref_verify.py`: **PASS 6/6** (`experiments/h10_reflection_rule_v5/verification.json`): 8 pre-run text hashes + dataset SHA256 `645ded59e5e0ac6ce5b0b732c9eaecee121dc46788360fe60a9faadc6a1b1467`; archive25 files /183,750 bytes full hashes (data1, records12, checkpoints12); 12-run grid all `ok`; replay all metrics max diff0; criteria, verdicts and ledger(12 new, prior1988, cumulative2000/2000 remaining0) recomputed.
- Code: `src/h10ref_freeze.py`, `src/h10ref_runner.py`, `src/h10ref_archive_manifest.py`, `src/h10ref_verify.py`, reused frozen `src/h10_arc_jepa_v2_model.py`; config `configs/h10_reflection_rule_v5.json`; prereg `preregistration/H10_REFLECTION_RULE_V5.md`; experiment `experiments/h10_reflection_rule_v5/`; external archive `~/ARC_Library/ARC_AOS_h10_reflection_rule_v5` (25 files, manifest committed).
- This exhausts the 2,000-run learning cap; no further training attempts are permitted without a new user-approved budget explicitly superseding the cap. Broad claims all remain NOT_VERIFIED.
