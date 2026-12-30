# Input-side IO time-evolution pilot (2026-12-30)

Derived input-delivery pilot on **Original ARC** (`arc/core.py` unchanged:
single shared dense W, fixed bounded activation, fixed readout coords 12/13,
width 28, horizon 8). Task is the PS02 joint quadratic family:
`u^2` at t=2, `v^2` at t=4, `w^2` at t=6; inputs u,v,w ~ U(-0.5,0.5) in coords
0,1,2; train 2048 / val 512 / test 2048; batch32; FP64; Adam lr3e-3 clip1;
Gaussian init; 6000 updates; 8 seeds (9701-9708).

## Only difference across arms: input-side delivery
- `D=0` baseline: one-shot input placed at h0 coords 0..2, never re-applied.
- `D>0`: input coordinates 0..2 are clamped to the raw input values for the
  first D update steps (input-side IO over time); all other coordinates evolve
  under the same W and phi; after step D the trajectory is autonomous.
Same W, same total updates (6000), same horizon (8), same readout, same params/MAC.

## Results (`io_time_v1_summary.json`, `io_time_v1_runs.csv`)
| arm | pass val<=.01 | pass test<=.01 | median val max NMSE | median test max NMSE | median first val gate |
|---|---:|---:|---:|---:|---:|
| D0 baseline | 8/8 | 8/8 | 0.001995 | 0.001984 | 1000 |
| D1 | 8/8 | 8/8 | 0.002003 | 0.001907 | 1000 |
| D2 | 8/8 | 8/8 | 0.001638 | 0.001746 | 1000 |
| D4 | 8/8 | 8/8 | 0.001396 | 0.001424 | 1000 |
| D6 | 8/8 | 8/8 | 0.001342 | 0.001328 | 1000 |

- Final median test NMSE improves from 0.001984 (D0) to 0.001424 (D4, -28%)
  and 0.001328 (D6, -33%).
- Paired per-seed wins vs D0: D1 5/8, D2 4/8, D4 5/8, D6 5/8. Noisy pilot:
  median improves substantially but not every seed; threshold gate (0.01)
  crossing median stays at 1000 updates because the task is easy for all arms.
- D=0 gradient check against `arc.core.loss_grad` is exact (max diff 0.0).

## Pilot v1 limits
Pilot only: one task family, width28, 8 seeds, CPU NumPy, clamped-input delivery
is a derived IO variant not present in frozen `arc/core.py`; no Transformer
comparison and no claim of general learning advantage.

## Pilot v2: harder PS02 groups + fine checkpoints (`pilot_v2.py`)
Same fixed ARC and D-clamp protocol; groups common `(0.5(u+v)^2, uv, u^2+v^2)`
and heterogeneous `(u^2, uv, u^4)` at t2/t4/t6, width28 horizon8, 8 fresh seeds
(9801-9808), 6000 updates, val eval every 100 updates (61 checkpoints/run),
D=0,2,4,6,8. D0 gradient check vs `arc.core.loss_grad` exact 0.

| group | arm | pass test<=.01 | median val NMSE | median test NMSE | gate<=.01 med | paired wins vs D0 |
|---|---|---:|---:|---:|---:|---:|
| common | D0 | 8/8 | 0.001376 | 0.001261 | 400 | - |
| common | D2 | 8/8 | 0.000674 | 0.000767 | 400 | 5/8 |
| common | D4 | 8/8 | 0.000767 | 0.000733 | 400 | 5/8 |
| common | D6 | 8/8 | 0.000664 | 0.000713 | 400 | 5/8 |
| common | D8 | 8/8 | 0.000664 | 0.000713 | 400 | 5/8 |
| heterogeneous | D0 | 5/8 | 0.008761 | 0.008105 | 900 | - |
| heterogeneous | **D2** | **8/8** | **0.002519** | **0.002544** | 850 | **6/8** |
| heterogeneous | D4 | 4/8 | 0.009477 | 0.008663 | 800 | 4/8 |
| heterogeneous | D6 | 6/8 | 0.008673 | 0.008685 | 750 | 3/8 |
| heterogeneous | D8 | 6/8 | 0.008673 | 0.008685 | 750 | 3/8 |

- Common: D2-D8 reduce median test NMSE by ~39-43% and median gate<=0.01 by 50 updates; paired wins 5/8.
- Heterogeneous (harder): D0 only 5/8 pass; D2 reaches 8/8 pass, median test NMSE -69%,
  6/8 paired wins; D4/D6/D8 do not improve monotonically (task-dependent, noisy).
- D6 and D8 identical for these readouts because all target times t2,t4,t6 are within both clamp windows.

## Input representation alignment pilot (`pilot_align_v1.py`)
Scalar task u in [-0.5,0.5], targets u^2@t2 and u^4@t4, width28 horizon6, 8 seeds
(9901-9908), 6000 updates, fine checkpoints every 100. Same fixed ARC W/phi/readout.
Only initial placement changes: `coord0` = h0[0]=u vs `readout_pair` = h0 = r*u
(u/sqrt2 at 12, -u/sqrt2 at 13; input on the same differential readout path as output).

| arm | pass test<=.01 | median val NMSE | median test NMSE | gate<=.01 med | gate<=.001 med | wins vs coord0 |
|---|---:|---:|---:|---:|---:|---:|
| coord0 | 8/8 | 0.000613 | 0.000605 | 800 | 1150 | - |
| **readout_pair** | 8/8 | **0.000130** | **0.000117** | **450** | **900** | **5/8** |

Placing input in the same representation as the output path lowers median test NMSE
5.2x and speeds both gates (800->450, 1150->900) within the same params/MAC/architecture;
paired wins 5/8 (not universal across seeds).

## Token-sequence input pilot (`pilot_token_seq_v1.py`)
Six-symbol reversal, fixed scalar codes, unique sequences train4096/val512/test2048,
width28 horizon12, outputs at columns6..11, orthogonal init, Adam lr1e-3, 4 seeds
2101-2104, 2000 updates (and 6000-update follow-up for time-evolved arms).
- `oneshot`: h0[:6]=all six token codes (standard ARC parallel initial placement)
- `time_coord0`: first 6 updates clamp coord0 to tokens sequentially
- `time_readout`: first 6 updates clamp readout pair (12,13) to r*token sequentially

| arm | test exact acc (median) | test pos acc | test MSE |
|---|---:|---:|---:|
| **oneshot** | **0.9998** | 0.9999 | 0.000421 |
| time_coord0 2k | 0.0996 | 0.652 | 0.02978 |
| time_readout 2k | 0.0244 | 0.500 | 0.06231 |
| time_coord0 6k | 0.4187 | 0.852 | 0.01141 |
| time_readout 6k | 0.2419 | 0.772 | 0.01729 |

Input-side time evolution **fails badly** versus one-shot parallel initial placement on
the discrete sequence-memory/reversal task; even 3x updates (6k) remains far below the
oneshot 2k baseline (exact 0.42 vs 1.00). Oneshot D0 BPTT matches arc.core exactly (0.0).

## Input alignment replication v2 (`pilot_align_v2.py`)
Same scalar task (u^2@t2,u^4@t4), fresh seeds 9911-9918, widths14/28, plus generic
hidden-coordinate control `coord5` (h0[5]=u) besides `coord0` and `readout_pair` r*u.

| width | arm | pass test | median val NMSE | median test NMSE | gate<=.01 med | wins vs coord0 |
|---:|---|---:|---:|---:|---:|---:|
|14| coord0 |7/8|0.002161|0.001764|600|-|
|14| coord5 |6/8|0.001837|0.001805|650|3/8|
|14| readout_pair |7/8|0.001693|0.001851|500|4/8|
|28| coord0 |7/8|0.001660|0.001845|600|-|
|28| coord5 |8/8|0.001402|0.001371|650|6/8|
|28| readout_pair |7/8|0.001605|0.001470|550|6/8|

**The large 5.2x alignment gain from pilot_align_v1 did not robustly replicate on fresh
seeds**: N14 readout_pair test NMSE is slightly worse than coord0, and N28 coord5
control is even lower than readout_pair. Modest N28 effect (~20% median) is not
specific to output representation. Treat pilot_align_v1's 5.2x as seed/task-specific
until larger confirmation.

## Pilot v3: width and training-recipe scaling of clamp-D2 (`pilot_v3.py`)
Same fixed ARC, PS02 groups common/heterogeneous, seeds 9801-9808, 6000 updates,
D=0 vs D=2, checkpoint every 250.

### Adam constant lr3e-3, widths 14/56
| group | width | arm | pass test | median test NMSE | gate<=.01 med | gate<=.001 med | wins vs D0 |
|---|---:|---|---:|---:|---:|---:|---:|
| common | 14 | D0 | 8/8 | 0.000786 | 500 | 1250 | - |
| common | 14 | D2 | 8/8 | 0.000798 | 500 | 1250 | 4/8 |
| common | 56 | D0 | 8/8 | 0.000983 | 500 | 750 | - |
| common | 56 | D2 | 8/8 | 0.002258 | 500 | 750 | 1/8 |
| heterogeneous | 14 | D0 | 4/8 | 0.010240 | 1250 | 4000 | - |
| heterogeneous | 14 | D2 | 2/8 | 0.015532 | 1125 | 4000 | 3/8 |
| heterogeneous | 56 | D0 | 5/8 | 0.008424 | 875 | 3000 | - |
| heterogeneous | 56 | D2 | 6/8 | 0.008089 | 750 | 1500 | 3/8 |

Clamp-D2 does **not** reproduce robustly across widths: worse at common N56 and
heterogeneous N14, only mixed at heterogeneous N56 (pass 5->6, median -4%, high-threshold
gate faster). The width28 D2 gain in v2 is width/task sensitive.

### AdamW wd0.01 + cosine lr3e-3->3e-4, width28
| group | arm | pass test | median val NMSE | median test NMSE | gate<=.001 med | wins vs D0 |
|---|---|---:|---:|---:|---:|---:|
| common | D0 | 8/8 | 0.000090 | 0.000093 | 750 | - |
| common | D2 | 8/8 | 0.000091 | 0.000101 | 750 | 2/8 |
| heterogeneous | D0 | 8/8 | 0.000370 | 0.000353 | 2125 | - |
| heterogeneous | D2 | 8/8 | 0.000267 | 0.000272 | 1750 | 5/8 |

AdamW+cosine improves both groups by ~10-15x over Adam constant; D2 is neutral on common
and modest (-23% median test, wins 5/8, faster gate<=.001) on heterogeneous.

## Phase-comm multi-memory clamp pilot (`pilot_phase_comm_clamp_v1.py`)
Width56 horizon27, 4 seeds 7001-7004, cosine lr3e-3->3e-4, 6000 updates:
D0 4/4 pass test both product/recall, median test max product/recall NMSE
0.003822/0.001375; D2 4/4 pass, 0.004630/0.001883 -> D2 slightly **worse** on this
long-horizon multi-output task. D0 gradient check vs arc.core exact 0.0.

## Same-budget baseline pilot: ARC vs LoopedTransformer / MLP (`pilot_vs_baselines_v2.py`)
Fixed Original ARC N28 (AdamW wd0.01 + cosine lr3e-3->3e-4, 6000 updates, batch32,
seeds 9801-9804, rows reused from pilot_v3) vs CUDA-graph-trained PyTorch baselines
with the same optimizer recipe on PS02 common/heterogeneous (4 seeds):
- LT_d6_m16: LoopedTransformer n_tokens3 d6 mlp16, params **443**, MAC/ex **6732**
  (about same MAC as ARC N28 6272, fewer params)
- LT_d8_m24: params **785** (about same params as ARC N28 784), MAC/ex **12432**
  (~2x ARC MAC)
- MLP_h112: direct 3-112-3 GELU, params **787**, MAC/ex **672** (same params,
  ~9x less MAC, no recurrence)

| model (params / MAC per ex) | common med test NMSE / pass | heterogeneous med test NMSE / pass |
|---|---:|---:|
| **ARC_N28_D0 (784 / 6272)** | **0.000114 / 4/4** | **0.000204 / 4/4** |
| ARC_N28_D2 (784 / 6272) | 0.000101 / 4/4 | 0.000206 / 4/4 |
| LT_d6_m16 (443 / 6732) | 0.002988 / 4/4 | 0.007978 / 3/4 |
| LT_d8_m24 (785 / 12432) | 0.000965 / 4/4 | 0.003523 / 4/4 |
| MLP_h112 (787 / 672) | 0.000289 / 4/4 | 0.097887 / 0/4 |

ARC N28 beats the same-MAC LoopedTransformer by ~26x (common) / ~39x (hetero), beats
the same-param LoopedTransformer (which uses ~2x MAC) by ~8.5x / ~17x, and beats the
same-param direct MLP on common by ~2.5x (with ~9x more MAC) while the MLP fails
heterogeneous completely. D0/D2 are ~equal under AdamW+cosine on this 4-seed subset.
Pilot caveats: 4 seeds, 2 synthetic groups, ARC CPU NumPy vs PyTorch GPU (wall not
compared), same AdamW+cosine recipe for baselines (not exhaustively tuned); this is
evidence for fixed-ARC task efficiency on these synthetic tasks, not yet frontier-scale
language/Transformer superiority.

## Limits (v2/align/token/v3/phase/baselines)
Small synthetic tasks, CPU/GPU mixed per above, 4-8 seeds, single seed variance still
noisy; clamped/time-evolved input and readout-pair placement are derived IO pilots not
present in frozen `arc/core.py`; positive clamp-D2 results on PS02 width28 are
width/recipe/task sensitive; sequence reversal, alignment replication and phase-comm
are negative/mixed and preserved as such.
