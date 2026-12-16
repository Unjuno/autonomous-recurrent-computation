# H06/R05 circuit-sharing and strong movement-cost learning intervention v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H06_SHARING_INTERVENTION_V1.md`; experiment: `../experiments/h06_sharing_intervention_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdicts:** `H06_LOWRANK_SHARING_NOT_SUPPORTED`; `H06_STRONG_MOVE_COST_NOT_SUPPORTED`; verifier PASS 6/6; new attempts 18; ledger 1,568/2000 (remaining 432).

Fresh data seed 2026125200, model seeds 2026125201–5203; width14 K1 A2 horizon6, 6000 updates, batch32, Adam lr0.001, CPU single thread; two synthetic tasks polynomial/nonpolynomial; 3 arms ×2 tasks ×3 seeds =18 runs all `ok`. Arms: DENSE_BASELINE (dense W), SHARED_LOWRANK_R7 (W=U14×7·V7×14 rank≤7, 308 params and analytic MAC1,176 equal baseline, truncated-SVD of baseline W0 init), MOVE_COST_MU05 (dense W + 0.5·mean|W| reward). Validation512 circuit diagnostics post-training: neuron state-ablation effective neurons (hidden0..11), temporal-boundary knockout effective paths, multi-output overlap, effective rank W via singular-value entropy.

| Arm | Val/Test pass | Median test NMSE | mean|W| | Eff. rank W | Eff. neurons | Eff. temporal paths | Output overlap | Shared neurons | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DENSE_BASELINE | 6/6 | 0.0008716 | 0.22746 | 11.456 | 9.079 | 3.8980 | 0.4701 | 11.0 | 3.406 |
| SHARED_LOWRANK_R7 | 5/6 | 0.0021107 | 0.21148 | **5.610** | **8.536** | 3.9770 | 0.5071 | 11.0 | 3.438 |
| MOVE_COST_MU05 | 3/6 | 0.0025091 | **0.05451** | 5.709 | **6.097** | 4.0641 | 0.4926 | 7.5 | 3.313 |

- **Low-rank sharing criteria:** quality preserved FALSE (pass 5<6; median 0.002111 > 1.25×0.0008716+1e-4=0.001190); effective rank lower TRUE (5.610<11.456); effective neurons <= baseline TRUE (8.536≤9.079) → `H06_LOWRANK_SHARING_NOT_SUPPORTED`.
- **Strong movement-cost criteria:** pass>=baseline FALSE (3<6; all 3 nonpolynomial seeds failed, test means 0.0043–0.0053); wire mass lower TRUE (0.0545<0.2275); effective neurons lower TRUE (6.097<9.079); effective temporal paths lower FALSE (4.064>3.898) → `H06_STRONG_MOVE_COST_NOT_SUPPORTED`.
- Interpretation: structural rank7 sharing genuinely compressed measured effective rank and slightly reduced effective neurons without changing parameter/MAC counts, but at a quality cost (one nonpolynomial failure, higher median NMSE). Stronger μ=0.5 strongly reduced wiring mass and effective neurons but degraded nonpolynomial task quality and did not reduce temporal path usage; both negative under prereg criteria. Low-rank W_eff still executed as dense 14×14 at inference; no inference speed/efficiency claim.
- Verifier PASS 6/6: pre-run 8 hashes + dataset SHA `e6f2d776490843b4360b1785d51385b13afc72bade559098ed1a648a8df2b96c`; 37-file archive/416,257 bytes full hash; 18-run grid/records; quality and all circuit diagnostics replay max abs diff 0 (including U@V=w factorization check); summary/per-family/criteria/verdict/ledger recomputed. No failure occurred.
- Limits: width14 K1 A2, two synthetic tasks, 3 fresh seeds, 6000 updates, one rank7 and one μ=0.5 setting, CPU only. proxies are narrow operational measures, not full circuit sharing or duplicated-vs-transported information economics; no specialist-circuit, basis, language, Transformer, broader H06/R05/H04/H14/R12 or final-target verification.
