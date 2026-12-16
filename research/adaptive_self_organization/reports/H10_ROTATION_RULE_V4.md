# H10/R11 rotation-equivariant quadratic rule-consistency intervention v4 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H10_ROTATION_RULE_V4.md`; experiment: `../experiments/h10_rotation_rule_v4/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H10_ROTATION_RULE_CONSISTENCY_NOT_SUPPORTED` (primary) and exploratory combined `H10_ROTATION_JEPA_RULE_CONSISTENCY_NOT_SUPPORTED`; independent verifier PASS 6/6; new attempts 12; ledger 1,901/2,000 (remaining 99).

New separately preregistered group-action task distinct from v3 swap proxy: raw (u,v) uniform[-1,1]^2, train2048/validation512/test1024, targets at times2/4/6 `y1=0.25(u²−v²)`, `y2=0.5uv`, `y3=0.25(u²+v²)`; view B is 90° rotation `(-v,u)`, exact transform `T(y)=(−y1,−y2,+y3)` and Pythagorean identity `y1²+y2²−y3²=0`. Fresh data seed 2026126500, model seeds 2026126501–6503. `ArcJEPA2Net` width14/pred_hidden16/horizon6/EMA tau0.99, 5000 updates, batch64, Adam lr0.003, clip1.0, CPU single thread; 4 arms ×3 seeds=12 runs all `ok`, all test pass 3/3.

- `SUPERVISED`: task MSE both views.
- `JEPA_EMA`: task MSE +0.1×EMA latent prediction MSE across views.
- `ROT_EQUIV`: task MSE +0.5×rotation-equivariance output penalty (primary).
- `ROT_JEPA`: task MSE +0.5×rotation penalty +0.1×EMA-JEPA prediction (exploratory).

## Results (medians over 3 seeds)

| Arm | Test pass | Median test mean NMSE | Latent CKA | Rotation error | Algebraic identity error | JEPA pred MSE | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|
| SUPERVISED | 3/3 | 0.00013986 | 0.108 | 0.00021697 | 0.000075786 | 0.05519 | 23.09 |
| JEPA_EMA | 3/3 | 0.00032237 | 0.5177 | 0.00074490 | 0.00026930 | 0.02856 | 40.00 |
| ROT_EQUIV | 3/3 | 0.00017266 | 0.1913 | 0.00031954 | 0.000059396 | 0.04830 | 23.02 |
| ROT_JEPA | 3/3 | 0.00012505 | 0.2365 | 0.00019616 | 0.000098879 | 0.02166 | 40.55 |

- **Primary ROT_EQUIV vs SUPERVISED:** quality criterion fails (median 0.00017266 > 0.00013986 even though both 3/3); rotation error worsens (0.00031954 > 0.00021697); algebraic identity error improves (0.000059396 < 0.000075786). Since all three are required → `H10_ROTATION_RULE_CONSISTENCY_NOT_SUPPORTED` (`H10_ROTATION_RULE_QUALITY_NOT_PRESERVED`, `H10_ROTATION_EQUIVARIANCE_NOT_IMPROVED`, `H10_ROTATION_ALGEBRAIC_IDENTITY_IMPROVED`).
- **Exploratory ROT_JEPA vs SUPERVISED:** quality preserved (0.00012505 ≤ 0.00013986, 3/3), rotation improved (0.00019616 < 0.00021697), algebraic identity worsens (0.000098879 > 0.000075786) → `H10_ROTATION_JEPA_RULE_CONSISTENCY_NOT_SUPPORTED`. Combined penalty improves NMSE and rotation but not the algebraic identity; rotation-only penalty improves only algebraic identity.
- **State/rule dissociation:** JEPA_EMA raises latent CKA from 0.108 to 0.5177 and lowers JEPA prediction MSE from 0.05519 to 0.02856, but worsens task NMSE and both rule errors. Higher cross-view latent alignment again does not equal better output computation-rule agreement; ROT_JEPA gets lowest JEPA prediction MSE 0.02166 and best NMSE 0.00012505 but still misses algebraic criterion.
- Absolute task NMSE is below gate 0.01 for all arms; relative quality criterion fails only for ROT_EQUIV (and JEPA_EMA not primary). Params W196 + predictor478 = 674. CPU ~23 s for supervised/ROT_EQUIV vs ~40–41 s for JEPA arms, CPU single-thread only.

## Verification and artifacts

- Independent verifier `src/h10rot_verify.py`: **PASS 6/6** (`experiments/h10_rotation_rule_v4/verification.json`): 8 pre-run text hashes + dataset SHA256 `c77afb25113c4e9f0588d9e1f3b5641f0b73bcb140b645892a5f0bf31c0897bf`; archive `archive_manifest.csv` 25 files / 184,706 bytes full hashes (data1, records12, checkpoints12); expected 12-run grid all `ok`; checkpoint replay max abs diff 0 for quality/rotation/algebraic/CKA/JEPA metrics; criteria, verdicts and ledger (12 new, prior1,889, cumulative1,901/2,000) recomputed.
- Code: `src/h10rot_freeze.py`, `src/h10rot_runner.py`, `src/h10rot_archive_manifest.py`, `src/h10rot_verify.py`, reused frozen `src/h10_arc_jepa_v2_model.py`; config `configs/h10_rotation_rule_v4.json`; prereg `preregistration/H10_ROTATION_RULE_V4.md`; experiment `experiments/h10_rotation_rule_v4/`; external archive `~/ARC_Library/ARC_AOS_h10_rotation_rule_v4` (25 files, manifest committed).
- Limits: tiny fixed-phi quadratic two-view rotation proxy, width14, one λ_equiv=0.5 and λ_jepa=0.1, 4 arms×3 fresh seeds, CPU only; output rotation/Pythagorean proxies and latent CKA only; no language/KV-cache/circuit-sharing/theorem or broad H10/R11/final-target verification.
