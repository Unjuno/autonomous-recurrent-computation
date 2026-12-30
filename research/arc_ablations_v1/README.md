# Queued ARC ablation pilot batches (AB-01..AB-17, paired 5 seeds)

Two execution batches from `research/analytical_study/ABLATION_TASKS.md`; all 17
tasks now have pilot receipts here plus separate receipts for AB-12/13/16/17.
**Original ARC is preserved** (`arc/core.py` untouched, hash checked); every
variant is a derived controlled intervention, not an Original ARC claim.

Shared task (`run_ablations.py`): u,v,w~U[-0.4,0.4] at input coords0..2;
targets at three times are `[0.5(u+v)^2, uv, u^2+v^2]`; train2048/val512/
test2048 fixed per paired seed0..4; default width64, horizon16, times
[3,7,11], batch128, 800 updates, AdamW cosine lr3e-3->3e-4 wd0.01 clip1.0,
FP32, one RTX3080 Laptop GPU. pass criterion max per-target normalized MSE
<=0.01 on held-out test (and val reported).

## Main ablation results (mean over 5 paired seeds; pass/5; paired test wins vs baseline)

| variant | val NMSE | test NMSE | pass test | wins/5 | params | MAC/ex |
|---|---:|---:|---:|---:|---:|---:|
| baseline Original ARC | 0.000233 | 0.000239 | 5 | — | 4,096 | 65,536 |
| AB01 tanh | 3.4808 | 3.4993 | 0 | 0 | 4,096 | 65,536 |
| AB01 ReLU | 0.2577 | 0.2772 | 0 | 0 | 4,096 | 65,536 |
| AB01 central_quad_clip | 0.000260 | 0.000249 | 5 | 2 | 4,096 | 65,536 |
| AB02 untied64 (T=16 matrices) | 0.000143 | 0.000106 | 5 | 5 | 65,536 | 65,536 |
| AB02 tied width256 (param-matched to untied) | 0.000176 | 0.000147 | 5 | 5 | 65,536 | 1,048,576 |
| AB05 width16 | 0.009169 | 0.008572 | 4 | 0 | 256 | 4,096 |
| AB05 width32 | 0.001164 | 0.000984 | 5 | 0 | 1,024 | 16,384 |
| AB05 width128 | 0.000145 | 0.000127 | 5 | 5 | 16,384 | 262,144 |
| AB06 horizon8 (times 2,4,6) | 0.000456 | 0.000391 | 5 | 0 | 4,096 | 32,768 |
| AB06 horizon24 (times 6,12,18) | 0.000157 | 0.000165 | 5 | 4 | 4,096 | 98,304 |
| AB08 learned readout | 0.000250 | 0.000251 | 5 | 3 | 4,160 | 66,560 |
| AB08 multi-fixed ports | 0.000222 | 0.000224 | 5 | 3 | 4,096 | 65,536 |
| AB09 streaming reinjection | 0.000338 | 0.000317 | 5 | 1 | 4,096 | 65,536 |
| AB10 periodic K=2 | 0.000269 | 0.000236 | 5 | 3 | 8,192 | 65,536 |
| AB10 periodic K=3 | 0.000212 | 0.000197 | 5 | 3 | 12,288 | 65,536 |
| AB10 periodic K=4 | 0.000134 | 0.000123 | 5 | 4 | 16,384 | 65,536 |
| AB15 terminal-only reward | 1.8705 | 1.8971 | 0 | 0 | 4,096 | 65,536 |
| AB15 curriculum reward | 0.000652 | 0.000622 | 5 | 0 | 4,096 | 65,536 |
| AB04 zero self-connections | 0.000300 | 0.000315 | 5 | 0 | 4,096 | 65,536 |

Findings:
- **AB-01 activation**: exact phi and clipped central-quadratic both pass 5/5
  with comparable error; tanh/ReLU fail 0/5 badly -> the specific bounded
  piecewise-quadratic activation is material on this task.
- **AB-02 weight sharing**: untied64 passes5/5 and beats baseline5/5 at same
  MAC with 16x params; tied width256 with the same65,536 params as untied64
  also passes5/5 and beats baseline, but costs16x MAC and has slightly higher
  error than untied64. Both matched-MAC and matched-parameter comparisons
  separate parameter count from causal reuse.
- **AB-05 width**: error decreases monotonically width16>32>64>128; width16
  passes only4/5; width128 beats baseline5/5 at4x params/MAC.
- **AB-06 horizon**: H8>H16>H24 error; H24 beats baseline4/5 at1.5x MAC.
  (Time-extrapolation beyond trained horizon not established in this pilot.)
- **AB-08 readout**: learned readout (+64 params, +1024 MAC) and multi-fixed
  ports both pass5/5 but give no clear mean-error gain (3/5 paired wins each).
- **AB-09 streaming reinjection**: passes5/5 but mean error worsens and wins
  only1/5 -> negative for this interface variant.
- **AB-10 matrix count**: K=2/3/4 periodic all pass5/5 at same MAC, params
  scale K; K4 gives lower mean error and4/5 paired wins -> extra phase
  parameters help modestly on this task.
- **AB-15 reward timing**: terminal-only reward fails0/5 catastrophically;
  curriculum passes5/5 but is worse than intermediate reward with0/5 wins ->
  intermediate teacher times are essential here.
- **AB-04 zero self-connections**: passes5/5 but slightly worse,0/5 wins.

## AB-17 adaptive termination pilot (`run_termination.py`)

Hold-output task: same ARC, target `0.5(u+v)^2` held for t=4..15, width64,
5 paired seeds; fixed horizon reads t=15. External observer stops when
successive outputs change <=tol twice (tol chosen on validation); learned
halt head is a linear logistic gate on h_t (65 extra params) supervised on
oracle first-good stop labels. Results mean±sd over 5 seeds:

| policy | normalized RMSE | mean stop time | early-stop frac | false-stop (>0.05 error) |
|---|---:|---:|---:|---:|
| fixed horizon t=15 | **0.00561 ±0.00059** | 15.0 | 0.0 | 0.0 |
| external observer (tol1e-3) | 0.00795 ±0.00373 | **6.62 ±0.56** | 0.999 | 0.0 |
| learned halt head (+65 params) | 0.01334 ±0.00338 | **4.0 ±0.0** | 1.0 | 0.0 |

External observer saves ~56% update steps with modest RMSE degradation; the
learned gate degenerates to always-stop at earliest t=4 (worst error and no
selectivity). Fixed horizon remains most accurate. Negative learned-halt result
preserved.

## Second batch: P2 ablations (AB-03,07,11,14 on shared task; AB-12/13/16 dedicated)

All still use paired seeds0..4 and the same frozen core hash; variants are
derived interventions, not Original ARC. Scripts: `run_ablations_p2.py`,
`run_sparsity_ab13.py`, `run_fastweight_ab12.py`, `run_precision_ab16.py`.

### AB-03 symmetry, AB-07 bias, AB-11 gate, AB-14 rank (main 5-seed task)

| variant | val NMSE | test NMSE | pass test | wins/5 | params | MAC/ex | notes |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.000233 | 0.000239 | 5 | — | 4,096 | 65,536 | transient gain 1.94 |
| AB03 symmetric | 0.9363 | 0.9325 | 0 | 0 | 4,096 stored / 2,080 unique | 65,536 | transient gain 1.000, fails badly |
| AB07 learned bias | 0.000346 | 0.000299 | 5 | 1 | 4,160 | 66,560 | passes, no mean gain |
| AB07 constant initial coordinate | 0.000308 | 0.000289 | 5 | 2 | 4,096 | 65,536 | passes, no mean gain |
| AB11 explicit gate | 0.002211 | 0.002140 | 5 | 0 | 4,224 | 68,608 | ~9x worse error, negative |
| AB14 factorized rank64 (exact class) | 0.000834 | 0.000642 | 5 | 3 | 8,192 | 131,072 | outlier seed, worse mean |
| AB14 rank48 | 0.000239 | 0.000206 | 5 | 3 | 6,144 | 98,304 | slightly lower mean, 1.5x budget, mixed |
| AB14 rank32 | 0.000431 | 0.000356 | 5 | 1 | 4,096 | 65,536 | matched budgets, worse |
| AB14 rank16 | 0.000687 | 0.000684 | 5 | 0 | 2,048 | 32,768 | worse, 0/5 wins |
| AB14 rank8 | 0.019683 | 0.019954 | 4 | 0 | 1,024 | 16,384 | passes4/5 threshold but 0/5 paired wins |

- **AB-03 symmetry**: symmetric W destroys the task (test NMSE ~0.93, 0/5 pass)
  and transient gain is 1.000 vs asymmetric 1.94 -> non-normal transient
  amplification is material here; negative.
- **AB-07 bias/constant coordinate**: both pass5/5 but worsen mean error
  (1/5 and 2/5 paired wins); no promotion.
- **AB-11 explicit gate**: passes5/5 at threshold but ~9x higher error and 0/5
  paired wins at +128 params/+128 MAC-proxy -> negative.
- **AB-14 rank**: no robust improvement. Rank48 slightly lower mean error but
  only3/5 wins at1.5x params/MAC; rank32 same params/MAC worse (1/5 wins);
  rank64 exact-factorization control has one outlier seed and worse mean;
  rank16/8 worse and0/5 paired wins (rank8 passes4/5 threshold but never beats
  baseline).

### AB-13 sparsity (dense vs structured masks vs post-training pruning)

| variant | density | nnz | MAC/ex | test NMSE | pass | batch1 ms | batch512 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 1.00 | 4,096 | 65,536 | **0.000239** | 5/5 | 5.46 | **5.42** |
| prune25 post-training | 0.75 | 3,072 | 49,152 | 0.1313 | 0/5 | 5.17 | 5.37 |
| prune50 post-training | 0.50 | 2,048 | 32,768 | 2.012 | 0/5 | 5.22 | 5.37 |
| prune75 post-training | 0.25 | 1,024 | 16,384 | 3.474 | 0/5 | 5.11 | 5.38 |
| prune90 post-training | 0.10 | 410 | 6,560 | 3.496 | 0/5 | 5.23 | 5.36 |
| block32 structured from scratch | 0.50 | 2,048 | 32,768 | 0.000984 | 5/5 | 6.49 | 6.70 |
| block16 structured from scratch | 0.25 | 1,024 | 16,384 | 0.008572 | 4/5 | 7.76 | 7.61 |

- Unstructured post-training magnitude pruning fails0/5 even at25% pruned;
  structured block training preserves feasibility much better at matched
  density (50% block passes5/5, error ~4.1x dense; 25% block passes4/5, error
  ~36x dense).
- Measured RTX3080 latency: at width64 structured block execution is **slower**
  than dense at batch1 and batch512 (9-40% slower); masked dense pruning does
  not reduce runtime. **No measured speed win**; negative preserved.

### AB-12 fast weights (additive vs delta vs implicit streaming ARC)

Task: d=8 scalar key/value memory, 12 writes, test conditions unique keys,
overwrite same keys, interference from distractors; 5 task seeds x 256 test
trials; analytic rules use8 params; derived implicit streaming ARC uses width64
with extra B=(64,9), 4672 params, 60,736 MAC/trial, trained1000 updates mixed
conditions (NOT Original ARC, explicitly streaming interface).

| rule | unique MSE / sign acc | overwrite MSE / sign acc | interference MSE / sign acc |
|---|---:|---:|---:|
| additive | 1.394 / 0.813 | 2.938 / 0.728 | 1.347 / 0.800 |
| delta | **0.856** / 0.754 | **0.348 / 0.913** | **1.253** / 0.619 |
| implicit streaming ARC | 1.527 / 0.549 | 1.498 / 0.552 | 1.538 / 0.552 |

- **Overwrite**: delta rule clearly dominates additive (MSE4.2x lower, sign acc
  +18.4pt) -> delta update solves overwrite where additive sums old+new.
- **Unique/interference**: delta lowers MSE but has lower sign accuracy -> split
  result / calibration caveat, not uniform dominance.
- **Implicit streaming ARC**: near chance (~0.55 sign accuracy), test MSE>1.2
  (worse than zero predictor) on all3 conditions after1000 updates despite much
  larger budget -> negative pilot; no claim about all possible training.

### AB-16 precision (FP64/FP32/BF16/FP16/INT8, state vs weights vs accumulator)

Training (width64, same task protocol, 5 seeds):

| training precision | test NMSE mean±sd | pass | note |
|---|---:|---:|---|
| FP64 | 0.000247 ± 0.000093 | 5/5 | matches FP32 reference closely |
| FP32 | 0.000239 ± 0.000089 | 5/5 | baseline |
| BF16 autocast | 0.000376 ± 0.000173 | 5/5 | slightly worse but stable |
| FP16 autocast | NaN / large (2 NaN, 2 errors>1) | 0/5 | FP16 training unstable at this lr/protocol (negative) |

Inference precision on the trained FP32 weights (5 seeds):

| mode | test NMSE mean | pass | relative to FP32 |
|---|---:|---:|---:|
| FP32 reference | 0.000239 | 5/5 | 1.00x |
| FP64 reference | 0.000239 | 5/5 | ~1.00x |
| FP16 weights / state / both | 0.000240-0.000241 | 5/5 | ~1.005-1.009x |
| FP16 chunk-accumulator | 0.000245 | 5/5 | ~1.02x |
| BF16 state / weights / both | 0.000275 / 0.000301 / 0.000341 | 5/5 | 1.15x / 1.26x / 1.43x |
| BF16 chunk-accumulator | 0.000639 | 5/5 | 2.67x |
| INT8 weights / state / both | 0.000928 / 0.000885 / 0.001638 | 5/5 | 3.9x / 3.7x / 6.9x |

- FP64 inference matches FP32; FP16 weights/state/accumulator are nearly lossless;
  BF16 precision losses are moderate; INT8 degrades ~4-7x but stays below the
  0.01 pass threshold. FP16 **training** destabilizes all seeds (negative).

## Verification

`verify_arc_ablations.py`: **13/13 PASS** (first batch: core hash,100 runs=20
variants×5 paired seeds finite, protocol/accounting, variant assertions, AB-17
termination assertions).
`verify_arc_ablations_p2.py`: **24/24 PASS** (core hash, SC-AB02 receipt, P2
50 runs/10 variants, AB-13 35 rows, AB-12 45 rows, AB-16 20 train +65 inference
rows, summary recomputation, accounting, scientific/negative assertions).
`AB-17` JSON, P2/AB12/AB13/AB16 CSV+JSON receipts are archived. No quantitative
claim beyond these pilot tasks; no frontier/equal-quality claim.

## Remaining backlog

All AB-01..AB-17 have paired-seed pilot receipts on synthetic task(s), but
confirmatory multi-task/multi-theory audits, larger language-scale
confirmations, SC-AB01/03-10 (sequential context, inventory done), and LP
tasks remain queued. Original ARC is not replaced; negative/mixed results above
are preserved.
