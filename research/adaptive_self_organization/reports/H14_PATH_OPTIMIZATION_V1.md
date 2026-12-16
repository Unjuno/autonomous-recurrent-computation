# H14/R10 reward-driven path-optimization proxy v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg:
[`../preregistration/H14_PATH_OPTIMIZATION_V1.md`](../preregistration/H14_PATH_OPTIMIZATION_V1.md);
experiment: [`../experiments/h14_path_optimization_v1/README.md`](../experiments/h14_path_optimization_v1/README.md);
ledger: [`../HYPOTHESIS_LEDGER.md`](../HYPOTHESIS_LEDGER.md).

## Verdict

**COMPLETE — `H14_PATH_OPTIMIZATION_SUPPORTED` (narrow effective-neuron
proxy); independent verifier PASS 6/6; zero new learning attempts; ledger
remains 1,328/2000.**

Re-analysis of 48 frozen H04/H06 checkpoints shows the `MOVE_COST` reward
(μ=0.1·mean|W|) reduced the causal effective-neuron count (state ablation on
validation 512, 12 hidden neurons) at equal 12/12 test quality: median
**6.707** vs BASELINE **8.521** (paired ratio median **0.830**, range
0.152–0.973), with top-1 impact share rising 0.2551 → 0.3595. Width (14) and
horizon (6) were fixed; every arm still had all 12 hidden neurons with positive
mean impact and the same median first validation-pass update (3000).
This is a narrow effective-neuron/width-concentration proxy, not evidence of
reduced required width/internal time, autonomous path optimization, or
circuit-level specialization.

## Results

| Arm | Test pass | Median effective neurons | Median top-1 share | Median active-positive neurons | First val-pass update |
|---|---:|---:|---:|---:|---:|
| BASELINE | 12/12 | 8.521 | 0.2551 | 12 | 3000 |
| CAUSAL_AGG | 12/12 | 9.584 | 0.2252 | 12 | 3000 |
| SHAPE_AGG | 11/12 | 9.358 | 0.2016 | 12 | 3000 |
| MOVE_COST | **12/12** | **6.707** | 0.3595 | 12 | 3000 |

Predeclared criterion: MOVE_COST test pass count >= BASELINE and median
effective_neurons < BASELINE → met.

Verification: independent `h14_path_optimization_verify.py` PASS 6/6
(dataset/48 checkpoint hashes against H04 archive manifest, full metric replay
max diff 0.0, verdict/analysis recompute, 7-file manifest hashes, zero new
learning).

## Limits and non-claims

Fixed width 14, horizon 6; only the existing H04/H06 L1-wiring reward is
re-analyzed (not a new H14 reward); no reduced-width/horizon training, no
gating/pruning, no path-level circuit or information-movement measurement.
Other arms are reported as context. H14/R10's broader claim of reward-driven
autonomous computation-path optimization reducing required width/internal time
remains **NOT_VERIFIED**; this study is a narrow proxy only. No specialist
circuit, basis, language, inference-efficiency, Transformer or final-target
claim. Remaining learning budget 672/2000.
