# Queued ARC ablation pilot batch (AB-01..AB-17 subset, paired 5 seeds)

First execution batch from `research/analytical_study/ABLATION_TASKS.md`.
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

## Verification

`verify_arc_ablations.py`: **13/13 PASS** (core hash,100 runs=20 variants×5
paired seeds finite, protocol/accounting, all variant/ablation assertions,
AB-17 termination assertions). `AB-17` JSON and main runs/summary files are the
receipts. No quantitative claim beyond this single synthetic pilot task.

## Remaining backlog

Still queued/unexecuted: AB-03 symmetry (P2), AB-07 bias (P2), AB-11 gates
(P2), AB-12 fast weights (P2), AB-13 sparsity (P2), AB-14 rank (P2), AB-16
precision (P2); plus full confirmatory multi-task/multi-theory audit and
larger language-scale confirmations. This batch is pilot-level (one synthetic
task) and is not used to replace Original ARC.
