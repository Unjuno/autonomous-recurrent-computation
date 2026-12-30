# Width768 sigma0.5 multi-seed full-epoch ARC vs matched GPT Transformer

Full-epoch follow-up to the positive width768 validation pilot in
`research/arc_tinystories_scale_wide_v1`. Same real TinyStoriesV2-GPT4-train
64MiB prefix (SHA256 `3de35101…`, remote full2,227,753,162 bytes), 32MiB train
split = **33,554,432 context8 windows**, val16,777,208 / test16,777,200;
full epoch once batch4096×8192 updates; top15+unk vocab16; fixed Original ARC
(`arc/core.py` unchanged, verified torch backend), width768 params **589,824**,
simplex15 prep4 horizon19, MAC/pred **19×768² =11,206,656**. No frontier-scale
LM available locally; no frontier claim.

## Configuration selection (from prior validation-only pilot)

In `arc_tinystories_scale_wide_v1`, matched 1024-update validation pilots
selected sigma_scale0.5 at width768 (val0.65210/1.55661 vs sigma0.75
0.65173/1.58032) and width768 beat width384/512 on validation at that budget;
3-seed pilot mean val0.65462/1.56083. Here width768 sigma0.5 (lr4e-4->4e-5,
the lr used in prior pilots) is trained for full epochs seeds0,1 (two seeds).

Matched GPT Transformer `TF_match_H19_w768` (2L d156 heads4 ff612, L19 padded;
params588,892 vs ARC589,824=0.998x; MAC11,227,632 vs11,206,656=1.002x) trained
on the same windows with bf16 train/FP32 eval. TF width768 lr was probed on
this data: lr6e-3 (300-step val-ish test0.6019/1.7664) beat lr12e-3
(0.4803/2.3197) and lr3e-3 (0.5950/1.7713); lr6e-3->6e-4 used. Strong
references: prior same-data `TF_strong_H19` n1 (params195,620/MAC3,740,720,
lower budget than width768) 0.6943/1.3096, and larger48MiB-split TF strong
0.6959/1.3128; no stronger-than-width768 GPT was trained (compute limit).

## Results (`arc_w768_*`)

| model (seeds0,1) | test token mean±sd | test BPC mean±sd | val token / BPC |
|---|---:|---:|---:|
| ARC768 sigma0.5 raw | 0.7012 ±0.0007 | 1.3000 ±0.0039 | 0.7018 / 1.3205 |
| **ARC768 sigma0.5 EMA.99** | **0.7027 ±0.0015** | **1.2935 ±0.0019** | 0.7043 / 1.3130 |
| **ARC768 sigma0.5 EMA.995** | **0.7021 ±0.0019** | **1.2927 ±0.0016** | 0.7032 / 1.3123 |
| **TF_match_H19_w768** | 0.6969 ±0.0007 | **1.2842 ±0.0083** | 0.7003 / 1.2988 |
| TF_strong_H19 (prior same32MiB data, n=1, 3x ARC256 budget) | 0.6943 | 1.3096 | 0.6957 / 1.3290 |

- **Width768 is a large ARC gain over width384 sigma0.5 n=3**: EMA.99
  0.6889/1.3615 -> **0.7027/1.2935** (+1.38pt token / -0.0680 BPC) at4x
  params/MAC (width768 n=2 vs width384 n=3 caveat). Raw already reaches
  0.7012/1.3000.
- **EMA token benefit is mixed at width768**: EMA improves mean token and BPC
  vs raw, but paired token wins only1/2 for EMA.99 (seed1 equal to raw) and
  0/2 for EMA.995; BPC wins2/2 for both. EMA.995 is slightly worse mean token
  (0.70215 vs0.70270) but better mean BPC (1.29270 vs1.29352). BPC gain is
  consistent; token gain is not.
- **Matched TF w768 comparison splits**: ARC768 EMA.99 token **0.7027** beats
  TF **0.6969** (+0.58pt, paired2/2), but TF BPC **1.2842** beats ARC
  **1.2935** (-0.0093, paired ARC0/2). Raw ARC likewise wins token but loses
  BPC. No overall matched-budget win. Budget match: params588,892/589,824=
  0.998x, MAC11,227,632/11,206,656=1.002x.
- **ARC768 EMA beats prior strong H19 n1 on both metrics** (0.7027/1.2935 vs
  0.6943/1.3096: +0.84pt/-0.0161 BPC; EMA.995 +0.78pt/-0.0169), but ARC768
  uses **3.015x params / 2.996x MAC** vs that strong reference. It wins at 3x
  budget, not at matched budget/efficiency; no stronger-than-width768 GPT was
  trained (compute limit).
- **Context8-majority 0.7267** token still exceeds ARC768 EMA.99 by2.4pt and
  all other neural models.
- No frontier-scale LM available locally; no frontier claim.

## GPU inference speed (`speed_bench_w768.py`, `speed_bench_w768.json`)

Fresh seeds0,1 weights, RTX3080 Laptop FP32 e2e median50 synchronized reps
after5 warmups. Batch1: ARC768 8.459ms vs TF w768 1.035ms -> **TF 8.17x
faster**. Batch512: ARC768 11.362ms vs TF w768 7.125ms -> **TF 1.59x faster**.
ARC has no speed advantage; >=3x ARC speed target unmet.

## Verification

`verify_tinystories_w768.py`: **21/21 PASS**. Checks frozen core hash, backend
equivalence, same64MiB data/baselines, ARC768 2-seed full-epoch protocol/
accounting/EMA.99+EMA.995/summary/curves, TF w768 2-seed protocol/summary/
curves and 1% budget match, mixed EMA token/BPC paired wins, split matched-TF
outcome (token win/BPC loss), improvement over width384, 3x-budget win over
prior strong H19 with 3.0x params/MAC, context8 dominance, and speed JSON/
ratios.

## Limits

Same64MiB TinyStories train prefix (32MiB train split), not full2GB train or
a frontier-scale LM; width768 main has two seeds (seeds0,1) due ~19min/seed
compute; no stronger-than-width768 GPT reference; speed measured on one GPU.
