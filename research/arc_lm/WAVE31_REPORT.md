# Wave 31 Report: Hybrid fixed-window attention + mechanism/robustness checks
(derived architectures; NOT Original ARC; enwik8 20MB bytes unless noted)

## 1. New architecture best: hybrid fixed-window causal attention + dense recurrence
`hybrid_attn_step_lm_v1.py`: q/k/v projections of the 32-d bottleneck token
embedding to rank 16, fixed causal window `window` (no growing KV cache),
attention context concatenated to the embedding before input projection into the
K2 M=2 I=2 dense recurrence (D=310). Rolling window = 32 tokens x 32 dims fixed.

Budget: params **296,734** (0.09945x), MAC at seq64 **288,752** (0.09791x;
worst-case steady window32 289,000) <= targets.

| variant | params | MAC | val_bpc | test_bpc |
|---|---:|---:|---:|---:|
| dense_D310 (no attention) | 290,238 | 281,480 | 2.4757 | 2.3643 |
| hybrid w8 | 296,734 | 288,218 | 2.4665 | 2.3611 |
| hybrid w16 | 296,734 | 288,428 | 2.4559 | 2.3467 |
| **hybrid w32 (new best)** | **296,734** | **288,752** | **2.4490** | **2.3437** |
| hybrid w64 | 296,734 | 289,016 | 2.4565 | 2.3421 |

Validation of hybrid_w32:
- 2k 3 seeds (s0/s1/s2): val 2.4490/2.4548/2.4526, test 2.3437/2.3408/2.3503
  -> **mean 2.4522 ± 0.0029 / 2.3449 ± 0.0049**, beating K2_M2_D315 3-seed
  2.4582 ± 0.0044 / 2.3563 ± 0.0040 by -0.0060 / -0.0114 bpc.
- 10k seed0: **2.2508 / 2.1482** (K2 10k: 2.2597/2.1532; -0.0089/-0.0050).
- Context eval (10k checkpoint, seq64-trained, batch16/batches16/seed1234):
  seq64 2.2774/2.1236, 128 2.2496/2.0743, 256 2.1927/2.0969, 512 2.1634/2.0598,
  1024 2.2205/2.0338. Beats K2 10k at all lengths (512: -0.0281 val/-0.0243 test;
  1024: -0.0246/-0.0206).

## 2. Synthetic mechanism diagnostics (`synthetic_tasks_v1_*`)
| task | model | accuracy (2k steps) |
|---|---|---:|
| copy32 | K2_M2_D315 | 0.0329 (chance; 10k still 0.03125) |
| copy32 | **hybrid_w32** | **0.1021** (partial, far from solved) |
| copy32 | TF d128 L2 ff256 | 1.000 |
| recall8 | K2_M2_D315 | 0.0698 (~chance 0.0625) |
| recall8 | **hybrid_w32** | **0.2366** |
| recall8 | TF d128 L2 ff256 | 0.3787 |
Fixed-window attention improves memory retrieval above chance but does NOT pass the
copy/associative-recall gate within 2k steps; TF copy is perfect and recall partial.

## 3. TF baseline lr/schedule sweep (L2 ff2d ctx64, 2k, seed0)
| config | val_bpc | test_bpc |
|---|---:|---:|
| d96 lr3e-3 cosine+EMA | **2.8813** | **2.8169** |
| d96 lr1e-3 cosine+EMA | 3.2615 | 3.2188 |
| d192 lr3e-3 cosine+EMA | **2.6612** | **2.5789** |
| d192 lr1e-3 cosine+EMA | 2.8728 | 2.7986 |
| d384 lr3e-3 cosine+EMA | 3.1279 | 3.0529 (too high) |
| d384 lr1e-3 cosine+EMA | **2.5917** | **2.4983** |
| d384 lr3e-4 cosine+EMA | 2.9547 | 2.8900 |
| Wave28 const lr1e-3: d96 3.0906/3.0297, d192 2.7991/2.7157, d384 2.6475/2.5597 |
Optimal lr/schedule for TF depends strongly on scale; even the best TF tuned points
are well above hybrid/K2 at matched MAC (e.g., hybrid_w32 10k 2.2508/2.1482 at
296,734 params/MAC 288,752 vs TF d384 best 2.5917/2.4983 at 2,589,952 params).

## 4. Robustness, long stream, memory, cross-episode
- **bf16/fp16 robustness** (`quant_robustness_v1.json`): full-model cast on val:
  K2 10k fp32 2.2757, bf16 2.2755 (-0.0002), fp16 2.2757 (0.0000);
  K3 60k fp32 2.1724, bf16 2.1726 (+0.0002), fp16 2.1724 (0.0000).
  Weight footprint: fp32 1.19MB -> bf16 0.60MB (int8 estimate 0.30MB).
- **65,536-token no-reset stream** (`long_stream_64k_v1.json`):
  K2 10k continuous 2.2102 vs reset64 2.2856 (delta **-0.0755**);
  K3 60k continuous 2.0961 vs reset64 2.1738 (delta **-0.0777**).
- **Cross-episode state carry** (64 well-separated 128-token episodes, carry state
  across unrelated episodes vs reset each): K2 delta **+0.0431 bpc** (worse),
  K3 delta **+0.0567 bpc** (worse) -> unrelated-episode carry hurts; no evidence
  of cross-episode cumulative reuse benefit in this architecture.
- **Peak CUDA memory scaling** (`memory_scaling_v1.json`, batch1 full forward):
  ours K2 peak MB 26.49 (T64), 26.69 (256), 26.95 (512), 27.48 (1024);
  TF d384 ctx1024 27.22, 31.59, 46.34, 96.68 MB. Ours grows +0.99MB while TF grows
  +69.46MB over T=64->1024 (fixed-state/fixed-window advantage).

## Limits
- hybrid_w32 3-seed only at 2k; 10k/context single seed; test copy/recall only 2k;
  other datasets/BPE not tested; full-forward 3x speed and frontier quality remain
  NOT ACHIEVED; cross-episode reuse not achieved (negative carry test); derived NOT ARC.
