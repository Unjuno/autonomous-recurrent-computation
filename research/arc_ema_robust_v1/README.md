# Fixed Original ARC: 8-seed / width-224 EMA replication (v1)

Robustness replication of the training-rule result from
`research/arc_multifamily_pilot_v1`. Frozen `arc/core.py` unchanged (text
SHA256 `888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597`); no
architecture or inference change.

## Protocol (`ema_robust_pilot.py`)

- Same H03 four-family tasks: input `u,v ~ U[-1,1]` once at coords 0,1;
  horizon 6; outputs at zero-based columns 1,3,5; fixed activation, single
  dense shared `W`, fixed differential readout. Families: polynomial,
  nonpolynomial, recurrent, mixed; output normalized by train variance (max of
  3 outputs).
- **8 fresh seeds 9701-9708** at **widths 56/112/224** (96 runs); batch 32,
  train 2048 / val 512 / test 2048, FP64 CPU; 6000 AdamW updates with
  wd=0.01 + cosine lr 3e-3 -> 3e-4, clip 1.0.
- From each single trajectory, four weight rules are evaluated paired:
  `raw` final iterate, `ema099` decay 0.99, `ema995` decay 0.995, `swa` uniform
  average of last 1500 iterates. EMA/SWA add training-side arithmetic and
  buffers only (~2N²/update per EMA; no extra inference params/MAC/latency).

## Results (`arc_ema_robust_v1_*`)

Medians are max-over-3-outputs test NMSE; pass is <=0.01 count out of 8 seeds;
wins are paired seeds with EMA below raw on the same trajectory.

| family | width | raw med (pass) | ema099 med (pass, wins) | ema995 med | swa med |
|---|---:|---:|---:|---:|---:|
| polynomial | 56 | 6.29e-5 (8/8) | **3.51e-5 (8/8, 8/8)** | 3.59e-5 | 4.10e-5 |
| polynomial | 112 | 3.29e-5 (8/8) | **2.59e-5 (8/8, 7/8)** | 2.67e-5 | 3.17e-5 |
| polynomial | 224 | 8.23e-5 (8/8) | **5.32e-5 (8/8, 8/8)** | 5.41e-5 | 6.00e-5 |
| mixed | 56 | 5.56e-5 (8/8) | **4.54e-5 (8/8, 8/8)** | 4.63e-5 | 5.22e-5 |
| mixed | 112 | 4.71e-5 (8/8) | **3.44e-5 (8/8, 8/8)** | 3.50e-5 | 3.85e-5 |
| mixed | 224 | 5.30e-5 (8/8) | **3.84e-5 (8/8, 7/8)** | 3.95e-5 | 4.68e-5 |
| recurrent | 56 | 7.93e-7 (8/8) | **6.97e-7 (8/8, 7/8)** | 7.14e-7 | 8.67e-7 |
| recurrent | 112 | 1.67e-6 (8/8) | **1.21e-6 (8/8, 7/8)** | 1.24e-6 | 1.46e-6 |
| recurrent | 224 | 2.24e-6 (8/8) | **1.98e-6 (8/8, 8/8)** | 2.00e-6 | 2.14e-6 |
| nonpolynomial | 56 | 0.01158 (4/8) | 0.01160 (4/8, 4/8) | 0.01172 | 0.01249 |
| nonpolynomial | 112 | 0.01329 (2/8) | 0.01316 (2/8, 3/8) | 0.01322 | 0.01364 |
| nonpolynomial | 224 | 0.01322 (1/8) | 0.01323 (1/8, 3/8) | 0.01329 | 0.01367 |

Findings:

- **EMA(0.99) replicates across fresh 8-seed cohorts and width 224.** For the
  three passing task families, EMA lowers the median in all 9 family-width
  cells with >=7/8 paired wins, including >=10% median reduction in all six
  polynomial/mixed cells (18-44% lower). It beats EMA(0.995) and tail-SWA
  medians in all 12 family-width cells.
- **Nonpolynomial remains mostly unsolved** (pass counts 4/8, 2/8, 1/8 at
  widths 56/112/224; median 0.0116-0.0133); EMA does not change pass counts and
  slightly worsens median in N56/N224. The isolated-target rescue for this
  failure is in `research/arc_nonpoly_rescue_v1`.
- Width alone is not monotone: polynomial/mixed medians are not lower at N224
  than N112 in this cohort; the pairing with EMA remains the robust signal.
- Scope: synthetic 2-input/3-output tasks, 8 seeds, 3 widths, single recipe,
  CPU FP64; no architecture/frontier claim.

## Verification

`verify_ema_robust.py`: **13/13 PASS** (frozen core, 96-row matrix, accounting,
summary/CSV consistency, finite curves, pass/wins/EMA dominance checks,
nonpolynomial negative).
