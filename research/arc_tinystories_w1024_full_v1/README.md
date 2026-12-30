# Width1024 full-epoch multi-seed follow-up on the positive validation pilot

Full-epoch follow-up to the only positive validation pilot in
`arc_tinystories_multiepoch_v1`: width1024 simplex15 prep4 H19 sigma0.5
lr6e-4->6e-5 improved val0.66760/1.47758, test0.66760/1.48329, EMA.99
0.66907/1.47396 over width768 baseline at1024 updates. Same real64MiB
TinyStoriesV2-GPT4-train prefix, 32MiB train split =33,554,432 context8
windows, val16,777,208 / test16,777,200, full epoch batch4096×8192 updates,
exact fast phi backend, fixed Original ARC (`arc/core.py` unchanged) with
seeds0,1. Width1024 params **1,048,576**, MAC/pred19×1024²=**19,922,944**.
Same-data retrained matched `TF_match_H19_w1024` (2L d208 heads8 ff824;
params1,048,112 vs ARC1,048,576, MAC19,965,504 vs19,922,944; lr3e-3 tuned at
400-step probe) and stronger1.5x `TF_strong_H19_w1024` (2L d256 heads2 ff1004;
params1,572,584, MAC29,942,784; lr3e-3) seed0, bf16 train/FP32 eval. No
frontier-scale LM available locally.

## Results (`arc_w1024_*`)

| model | test token | test BPC | val token / BPC |
|---|---:|---:|---:|
| ARC1024 lr6e-4 raw (seeds0,1) | 0.7049 | 1.2676 | 0.7056 / 1.2876 |
| ARC1024 lr6e-4 EMA.99 | **0.7080** | **1.2576** | 0.7081 / 1.2789 |
| **ARC1024 lr6e-4 EMA.995** | **0.7087** | **1.2560** | 0.7080 / 1.2779 |
| **TF_match_H19_w1024** (seed0) | **0.7159** | **1.2159** | 0.7120 / 1.2381 |
| TF_strong_H19_w1024 lr3 (seed0, negative) | 0.6860 | 1.3348 | 0.6890 / 1.3432 |
| TF_strong_H19_w1024 lr1.5 (seed0, fixed) | 0.7080 | 1.2325 | 0.7079 / 1.2545 |

- **Width1024 full-epoch confirms positive scaling vs width768**: ARC EMA.995
  0.7087/1.2560 vs width768 lr8 n3 EMA.995 0.7049/1.2798: **+0.39pt token /
  -0.0238 BPC** at1.78x params/MAC (n=2 vs n=3 caveat). EMA improves raw
  pair2/2 on both token and BPC; EMA.995 vs .99 token1/2, BPC2/2.
- **Matched TF w1024 is much stronger**: 0.7159/1.2159 (params1,048,112 vs
  ARC1,048,576=0.9996x; MAC19,965,504 vs19,922,944=1.0021x) beats ARC1024
  EMA.995 on both metrics by **+0.72pt / -0.0401 BPC**, and beats both ARC
  seeds individually on both metrics. lr probe: lr3e-3 beat lr6e-3 at400
  updates; full training wall586.1s.
- **Stronger1.5x TF needed lr fix**: lr3e-3 strong training underperformed
  badly (0.6860/1.3348; negative lr-instability result preserved). Lowering to
  lr1.5e-3 reached **0.7080/1.2325**: beats ARC1024 EMA.995 BPC by -0.0235,
  while ARC token is +0.074pt higher -> split; still matched TF1024 remains
  better than both.
- **Spectral diagnostics** (`spectral_diagnostics.json`): trained ARC W
  seeds0,1 have singular max5.98/5.93, min0.228/0.257, stable rank54.0/54.9,
  nonnormality departure0.0338/0.0336, full rank (1024 singular values above
  0.01*max) vs initial orthogonal stable rank1024/nonnormality0. These align
  with analytic I/II/IV observations of low effective stable rank and modest
  nonnormality after training.
- GPU speed (fresh trained weights): batch1 TF match/strong **8.15x/8.48x**
  faster than ARC1024; batch512 TF match/strong **1.19x/1.23x** faster (the
  batch512 gap shrinks at width1024, but ARC is still slower).
- Larger real corpus acquisition for next scale: downloaded first128MiB
  TinyStoriesV2-GPT4-train prefix (134,217,728 bytes, SHA256
  `7fdce72e…`, `future_data_prefix128.json`); not trained in this study.

## Verification

`verify_tinystories_w1024.py`: **19/19 PASS** (core hash, fast backend equiv,
data/baselines, ARC1024 2-seed protocol/summary/curves, matched/strong-lr3/
strong-lr1.5 TF protocol/summary/curves, budget match, EMA/paired wins,
width1024>width768, matched TF win over both seeds, strong-lr3 negative,
strong-lr1.5 split, spectral diagnostics, speed JSON/ratios, future128MiB
prefix metadata). `verify_fast_backend.py` PASS; all prior verifiers and
all-work pass.

## Limits

Same64MiB prefix/32MiB train split; ARC n=2, TF matched/strong n=1; no
frontier LM locally; speed single GPU.
