# H14/R10 path-optimization effective-neuron proxy v1 — zero-learning analysis

Status: **COMPLETE — verdict `H14_PATH_OPTIMIZATION_SUPPORTED` (narrow proxy);
independent verifier PASS 6/6.** Zero new learning attempts; ledger unchanged
**1,328/2000** (remaining 672).

- [result.json](result.json), [models.csv](models.csv), [h14_manifest.json](h14_manifest.json), [verification.json](verification.json)
- Prereg: [`../../preregistration/H14_PATH_OPTIMIZATION_V1.md`](../../preregistration/H14_PATH_OPTIMIZATION_V1.md)
- Report: [`../../reports/H14_PATH_OPTIMIZATION_V1.md`](../../reports/H14_PATH_OPTIMIZATION_V1.md)

## Question and inputs

Re-analysis of the 48 frozen `h04_h06_aggregation_cost_v1` checkpoints, asking
whether the `MOVE_COST` reward (μ=0.1·mean|W|) reduced effective width usage
(measured by causal neuron state ablation on validation 512, hidden neurons
0..11, effective neuron count `exp(entropy(p))`) at equal quality, relative to
`BASELINE`. Width and horizon stay fixed (14/6); no new reward or reduced
width/horizon training.

## Results (12 runs per arm, 4 families × 3 seeds)

| Arm | Test pass | Median effective neurons (max 12) | Median top-1 share | Median active-positive neurons | Median first val-pass update |
|---|---:|---:|---:|---:|---:|
| BASELINE | 12/12 | 8.521 | 0.2551 | 12 | 3000 |
| CAUSAL_AGG | 12/12 | 9.584 | 0.2252 | 12 | 3000 |
| SHAPE_AGG | 11/12 | 9.358 | 0.2016 | 12 | 3000 |
| MOVE_COST | **12/12** | **6.707** | 0.3595 | 12 | 3000 |

- Paired MOVE_COST/BASELINE effective-neuron ratio: median **0.8296** (range
  0.1518–0.9726).
- Predeclared rule: MOVE_COST pass count 12 >= BASELINE 12 and median
  effective neurons 6.707 < 8.521 → **`H14_PATH_OPTIMIZATION_SUPPORTED`**.
- However `active_positive_neurons` is 12 in every arm and first validation
  pass update is 3000 in every arm; top-1 share rises modestly (0.3595 vs
  0.2551). This is only a concentration/effective-neuron proxy, not reduced
  required width or internal time.

## Limits

Fixed width 14, horizon 6; uses existing L1-wiring reward from H04/H06, not a
newly designed path reward; no reduced-width/reduced-horizon training, no
gate/pruning, no path-level circuit measurement. Narrow H14/R10 proxy result;
negative for broader claims of autonomous path optimization.
