# Fixed Original ARC multi-family scaling and EMA weight averaging (v1)

A training-rule pilot on the frozen Original ARC (`arc/core.py` unchanged,
text SHA256 `888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597`).
No architecture or inference change: one-shot input in coords 0,1; horizon 6;
fixed piecewise-quadratic activation; single dense shared `W`; fixed differential
readout at zero-based output columns 1,3,5.

## Protocol (`multifamily_ema_pilot.py`)

- Input `u,v ~ U[-1,1]` placed once in coords 0,1. Four task families from the
  ARC-AOS H03 protocol: polynomial, nonpolynomial (`sin/abs/rational`),
  recurrent (six-step nonlinear iteration read at steps 2,4,6), and mixed.
- Widths 56/112; fresh seeds 9801-9803; train 2048 / val 512 / test 2048;
  batch 32; FP64 CPU; 6000 updates of AdamW wd=0.01 + cosine lr 3e-3 -> 3e-4,
  clip 1.0. Outputs normalized by train target variance (max over 3 outputs).
- Each single training trajectory yields four weight rules evaluated at final
  test (paired, no test-based selection): `raw` final iterate; `ema099` EMA
  decay 0.99; `ema995` EMA decay 0.995; `swa` uniform average of the last 1500
  iterates (updates 4501-6000). Weight averaging adds training-side arithmetic
  and one/two weight buffers (roughly 2N² per EMA update, ~11% of dense BPTT
  MAC proxy; no added inference parameters, MAC, or latency).

## Results (`arc_multifamily_ema_v1_*`)

Medians are max-over-3-outputs test NMSE; pass is test NMSE <=0.01 count over
3 seeds; wins are paired seeds with EMA/ SWA lower than raw on the same trajectory.

| family | width | raw median (pass) | ema099 median (pass, wins vs raw) | ema995 median | swa median |
|---|---:|---:|---:|---:|---:|
| polynomial | 56 | 7.46e-5 (3/3) | **5.51e-5 (3/3, 3/3)** | 5.59e-5 | 6.13e-5 |
| polynomial | 112 | 3.67e-5 (3/3) | **2.77e-5 (3/3, 3/3)** | 2.84e-5 | 3.26e-5 |
| mixed | 56 | 6.93e-5 (3/3) | **5.41e-5 (3/3, 3/3)** | 5.50e-5 | 6.23e-5 |
| mixed | 112 | 7.51e-5 (3/3) | **5.19e-5 (3/3, 3/3)** | 5.23e-5 | 5.57e-5 |
| recurrent | 56 | 3.41e-6 (3/3) | **3.40e-6 (3/3, 3/3)** | 3.47e-6 | 3.89e-6 |
| recurrent | 112 | 3.54e-6 (3/3) | **1.68e-6 (3/3, 3/3)** | 1.72e-6 | 2.00e-6 |
| nonpolynomial | 56 | 0.0185 (0/3) | 0.0187 (0/3, 1/3) | 0.0188 | 0.0193 |
| nonpolynomial | 112 | 0.0161 (0/3) | 0.0161 (0/3, 3/3) | 0.0161 | 0.0167 |

Findings:

- EMA decay 0.99 improves the paired median on **all five passing family-width
  cells** (polynomial, mixed, recurrent at both widths), with 3/3 paired test
  wins in each; reductions are ~22-26% on polynomial/mixed and ~52% on recurrent
  N112 (recurrent N56 is already ~3e-6, so only a tiny change). Validation
  medians agree (poly 7.50e-5->5.50e-5 N56; 3.73e-5->2.93e-5 N112; mixed
  7.19e-5->5.91e-5 N56; 8.36e-5->5.80e-5 N112; recurrent N112
  3.93e-6->1.82e-6).
- EMA 0.995 is consistently slightly worse than EMA 0.99 on medians in all
  eight family-width cells, and late-tail SWA is worse than EMA 0.99 everywhere
  here; simple final-iterate AdamW was not the best weight readout.
- **Negative preserved:** nonpolynomial fails the 0.01 threshold at both widths
  and every weight rule (median ~0.016-0.019); EMA does not rescue it, and on
  nonpolynomial N56 EMA is slightly worse than raw (0.0187 vs 0.0185, 1/3
  wins). Width 56->112 also does not reliably improve nonpolynomial or mixed
  level, while recurrent N112 improves strongly.
- Scope: 3 seeds, 4 synthetic families, widths 56/112, CPU FP64, single training
  recipe. This is a modest paired training-rule improvement (ema099 readout from
  the same trajectory), not a frontier or architecture claim; broader seeds,
  tasks, and scaling remain to be tested.

## Verification

`verify_multifamily.py` checks frozen core hash, run matrix, accounting,
CSV/JSON summary consistency, curves, pass/fail counts, and paired win counts.
Result: **11/11 PASS**.
