# Fixed Original ARC scaling to widths 56/112 with longer horizon

This pilot tests the fixed Original ARC (`arc/core.py` unchanged, text SHA256
`888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597`) at widths
28/56/112 and horizon 16 on two task groups, then compares widths 56/112 with
conventional baselines at matched parameter/MAC budgets. Pure ARC pilot; no
architecture changes; derived benchmark comparisons only.

## Protocol (`arc_scale_pilot.py`)

- Inputs `u,v,w ~ U[-0.4,0.4]` placed once in state coordinates 0,1,2; rest zero.
- Horizon 16; three outputs read at zero-based columns 3,7,11 (internal updates
  4,8,12) through the fixed readout `(h[12]-h[13])/sqrt(2)`.
- Groups: `common_long` targets `(0.5(u+v)^2, uv, u^2+v^2)`;
  `heterogeneous_long` targets `(u^2, uv, u^4)`.
- Splits train 2048 / val 512 / test 2048 per seed; batch 32; FP64 CPU;
  AdamW wd=0.01 + cosine lr 3e-3 -> 3e-4, clip 1.0, 6000 updates; 3 fresh seeds
  9801-9803. No test-based selection. Gate is max active validation NMSE.

### ARC scaling result (`arc_scale_v1_*`)

| group | width | params | MAC/ex | test pass <=0.01 | median val NMSE | median test NMSE | gate<=0.01 | gate<=0.001 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| common_long | 28 | 784 | 12544 | 3/3 | 7.77e-5 | 8.79e-5 | 1000 | 2000 |
| common_long | 56 | 3136 | 50176 | 3/3 | 1.89e-5 | **1.59e-5** | 1000 | 2000 |
| common_long | 112 | 12544 | 200704 | 3/3 | 2.55e-5 | 2.04e-5 | 1000 | 2000 |
| heterogeneous_long | 28 | 784 | 12544 | 3/3 | 3.16e-4 | 3.04e-4 | 1000 | 3000 |
| heterogeneous_long | 56 | 3136 | 50176 | 3/3 | 1.95e-4 | 1.66e-4 | 1000 | 4000 |
| heterogeneous_long | 112 | 12544 | 200704 | 3/3 | 1.05e-4 | **8.85e-5** | 2000 | 4000 |

All six cells pass 3/3 on held-out test. Median error improves strongly from
width 28 to 56/112 in both groups (common 5.5x at 56; heterogeneous 3.4x at 112),
though common is non-monotone between 56 and 112. Wider models use more MAC, so
this is a quality/scale result, not a MAC-efficiency result.

## Conventional baselines at widths 56/112 (`baselines_scale_pilot.py`)

Same tasks, splits, batch stream, updates (6000), and AdamW wd0.01 + cosine
lr3e-3->3e-4 recipe; CUDA-graph-trained PyTorch baselines on GPU. Params and
analytic MAC/ex are reported for every baseline. Models:

- `LT`: LoopedTransformer (3 input tokens, d12/mlp14 for N56; d27/mlp20 for N112),
  one shared Transformer block iterated 16 times, read at 3 output steps; MAC
  matched to ARC (~94-99% of ARC MAC), fewer parameters.
- `LT_PARAM`: larger LoopedTransformer matched to ARC parameter count
  (d19/mlp36 N56; d42/mlp57 N112), using ~2.8-2.9x ARC MAC.
- `GRU`: standard GRU recurrence (d30 N56; d62 N112) with matched parameters and
  slightly lower MAC (~87-92% of ARC MAC); same Adam recipe.
- `MLP`: direct 3-h-3 GELU MLP matched to ARC parameters (h448/h1792), using
  ~18.7x fewer MAC/ex (non-recurrent, no time evolution).
- `RNN_TANH` / `RNN_TANH_FIXED`: same width/input/horizon as ARC but tanh
  activation, with learned scalar head or the same fixed differential readout.

| model | params | MAC/ex | common median test NMSE (pass) | heterogeneous median test NMSE (pass) |
|---|---:|---:|---|---|
| **ARC N56** | 3136 | 50176 | **1.59e-5 (3/3)** | **1.66e-4 (3/3)** |
| **ARC N112** | 12544 | 200704 | **2.04e-5 (3/3)** | **8.85e-5 (3/3)** |
| GRU N56 | 3181 | 43560 | 2.14e-4 (3/3) | 1.97e-3 (3/3) |
| GRU N112 | 12525 | 185256 | 7.00e-5 (3/3) | 7.23e-4 (3/3) |
| LT N56 | 1107 | 47304 | 7.98e-4 (3/3) | 7.28e-3 (2/3) |
| LT N112 | 4422 | 199746 | 1.41e-4 (3/3) | 2.71e-3 (3/3) |
| LT_PARAM N56 | 3134 | 140562 | 1.47e-4 (3/3) | 2.59e-3 (3/3) |
| LT_PARAM N112 | 12532 | 580860 | 8.26e-5 (3/3) | 9.62e-4 (2/3) |
| MLP N56 | 3139 | 2688 | 1.45e-4 (3/3) | 0.109 (0/3) |
| MLP N112 | 12547 | 10752 | 3.56e-4 (3/3) | 0.141 (0/3) |
| RNN_TANH N56/N112 | 3193/12657 | 50344/201040 | 1.86 (0/3) | 1.94-1.96 (0/3) |
| RNN_TANH_FIXED N56/N112 | 3136/12544 | 50176/200704 | 3.47 (0/3) | 2.15 (0/3) |

Key comparisons at these budgets:

- ARC beats the MAC-matched LoopedTransformer by **~50x / 44x** (N56 common /
  heterogeneous) and **~6.9x / 31x** (N112), with at most 1.1x its MAC.
- ARC beats the parameter-matched LoopedTransformer (which uses ~2.9x ARC MAC)
  by **~9.3x / 16x** at N56 and **~4.0x / 11x** at N112.
- ARC beats the parameter/MAC-matched GRU by **~13.5x / 11.9x** at N56 and
  **~3.4x / 8.2x** at N112, while using ~8-15% more MAC than the GRU.
- The direct MLP is a mixed control: with the same parameter count and far fewer
  MAC it fits common reasonably (ARC is 9-17x lower NMSE at ~19x more MAC), but it
  fails heterogeneous completely (0/3; median NMSE 0.11-0.14 vs ARC 1e-4).
  Thus ARC is not universally MAC-efficient; its clear advantage here is fitting
  the heterogeneous group that the direct MLP cannot.
- The plain tanh RNN variants failed to train under this recipe (median NMSE
  1.9-3.5, 0/3), so they are preserved as a negative baseline result and are
  not used as the primary conventional RNN comparison; GRU is the strong one.

Earlier work at width 28 with the same tasks showed the same qualitative pattern
vs LoopedTransformer/MLP, but at smaller scale; this pilot extends it to widths
56/112 and adds a strong matched GRU baseline.

## Verification

`verify_scale_pilot.py` checks frozen core hash, complete run matrix, analytic
params/MAC accounting, summary/CSV consistency, finite curves, and ARC row reuse.
Result: **14/14 PASS** (see `arc_scale_v1_*`, `arc_baselines_scale_v2_*`).

## Limits

- Synthetic scalar regression, 3 seeds, 2 task groups; `u,v,w` inputs only.
- ARC is CPU NumPy FP64; baselines are PyTorch GPU; wall-clock speed is not
  compared. Baseline learning recipe is shared, not exhaustively tuned.
- These are compact conventional baselines, not frontier-scale language models;
  no frontier/language superiority is implied or established.
- The ARC scale result is quality scaling at higher MAC, not a demonstration of
  parameter/MAC efficiency over direct MLPs on the common group or of broad
  language ability.
