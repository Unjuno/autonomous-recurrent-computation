# Width768 3-seed full-epoch scale, validation LR/EMA pilots, and stronger-than-width768 GPT reference

Follow-up to `arc_tinystories_w768_full_v1` (width768 n=2). Same real
TinyStoriesV2-GPT4-train 64MiB prefix (SHA256 `3de35101…`, remote
2,227,753,162 bytes), 32MiB train split =33,554,432 context8 windows, val
16,777,208 / test16,777,200, full epoch once batch4096×8192 updates,
top15+unk vocab16, fixed Original ARC (`arc/core.py` unchanged). Width768
params589,824/MAC11,206,656, simplex15 prep4 H19, sigma_scale0.5 (validated
in prior pilots).

## Implementation optimization (`arc_core_torch_fast.py`)

Added a custom autograd phi storing only derivative d for backward; exact
numerical equivalence to verified `arc_core_torch`:
`fast_backend_equivalence.json`: forward max diff **0.0**, NLL loss diff
**0.0**, gradient max diff **8.88e-16** (float64). Training seed2 used this
exact backend with wall773.2s vs prior seeds1108.1/1110.6s (~1.43x faster
implementation only; no architecture change). Seeds0,1 quality results are
reused from published `arc_tinystories_w768_full_v1`; seed2 is new.

## Validation pilots

- **LR validation sweep** (width768 sigma0.5, seed0, 1024 updates=4.19M
  windows, 32MiB split; lr4e-4 row from prior `arc_tinystories_scale_wide_v1`):
  - lr2e-4: val **0.63953/1.66886** (test0.6298/1.6876)
  - lr4e-4: val **0.65796/1.56389** (test0.6484/1.5796)
  - **lr8e-4: val 0.66577/1.49855** (test0.6619/1.4946)
  - Validation finds **lr8e-4 better than lr4e-4** (+0.78pt/-0.065 BPC in
    pilot). Preserved as a positive pilot finding; the 3-seed full runs below
    still use pre-existing lr4e-4 (full lr8e-4 retraining remains future work,
    so width768 full results may underestimate lr8 potential).
- **Larger48MiB-slice validation pilot** (same64MiB prefix repartitioned train
  50,331,648 windows; width768 sigma0.5 lr4e-4, seeds0,1,2, 1024 updates):
  val **0.65015/1.58845**; test raw0.65007/1.58263; EMA.99
  0.65316/1.57570; **EMA.99 improves raw paired token3/3 and BPC3/3**.
  (Different val/test split from 32MiB study, so not directly comparable in
  absolute value; demonstrates larger-slice multi-seed validation.)
- Sigma0.5 and EMA.99/.995 selection/tracking inherited from prior
  validation-only pilots; all negative/positive pilot rows preserved.

## Width768 full-epoch n=3 vs matched and stronger GPT

| model | test token mean±sd | test BPC mean±sd | val token / BPC |
|---|---:|---:|---:|
| ARC768 sigma0.5 raw (seeds0–2) | 0.7002 ±0.0018 | 1.3032 ±0.0063 | 0.7015 / 1.3210 |
| **ARC768 sigma0.5 EMA.99 (seeds0–2)** | **0.7023 ±0.0013** | **1.2944 ±0.0020** | 0.7036 / 1.3136 |
| **ARC768 sigma0.5 EMA.995 (seeds0–2)** | **0.7017 ±0.0016** | **1.2935 ±0.0018** | 0.7036 / 1.3127 |
| **TF_match_H19_w768 (n=3)** | 0.6967 ±0.0006 | **1.2828 ±0.0064** | 0.7004 / 1.2977 |
| **TF_strong_H19_w768 (1.5x budget, n=1)** | **0.7034** | **1.2619** | 0.7014 / 1.2738 |

- **Matched width768 n=3 confirms the n=2 split**: ARC768 EMA.99 token
  **0.7023** beats TF **0.6967** (+0.55pt, paired ARC wins token **3/3**),
  while TF BPC **1.2828** beats ARC **1.2944** (-0.0116, paired ARC loses BPC
  **0/3**). Raw ARC also wins token (0.7002 vs0.6967) but loses BPC
  (1.3032 vs1.2828). Budget match: params588,892/589,824=0.998x,
  MAC11,227,632/11,206,656=1.002x. No overall matched-budget win.
- **EMA at n=3**: EMA.99 improves mean token+BPC over raw, BPC paired3/3,
  token paired2/3 (seed1 equal). EMA.995 slightly lowers mean token vs.99
  (0.70166 vs0.70227; paired0/3) but lowers mean BPC (1.29350 vs1.29440;
  paired3/3): BPC-specialist vs token-specialist. Both beat raw BPC3/3.
- **Stronger-than-width768 GPT reference (1.5x budget: params884,520/
  MAC16,853,760, n=1)** reaches **0.7034/1.2619** and beats ARC768 EMA.995 on
  both metrics (+0.17pt token / -0.0316 BPC; 1.50x params/MAC). Strong lead
  remains at higher budget.
- Width768 n=3 EMA.99 improves over width384 n=3 (0.6889/1.3615) by
  **+1.33pt / -0.0671 BPC** at4x params/MAC.
- **Context8-majority 0.7267** token still exceeds all neural models
  (strong0.7034, ARC768 EMA.99 0.7023, TF0.6967).
- Note: validation LR pilot found lr8e-4 much better than lr4e-4; the full
  runs above retain lr4e-4, so lr8e-4 full retraining is a promising next step
  not yet counted.
- No frontier-scale LM available locally; no frontier claim.

## GPU inference speed (`speed_bench_scale.py`, `speed_bench_scale.json`)

Fresh seed2 ARC/TF matched weights and strong seed0 weights, RTX3080 Laptop
FP32 e2e median50 reps after5 warmups. Batch1: ARC768 7.977ms vs TF match
0.989ms (**TF 8.07x faster**), strong0.987ms (**8.09x**). Batch512: ARC768
11.062ms vs TF match7.127ms (**TF 1.55x faster**), strong7.642ms (**1.45x**).
ARC has no speed advantage; >=3x ARC speed target unmet.

## Verification

`verify_tinystories_w768_scale.py`: **25/25 PASS**. Checks frozen core hash,
exact fast-backend equivalence JSON, both data splits/baselines, LR sweep
ordering (lr8>lr4>lr2), larger48MiB 3-seed pilot protocol/EMA wins, ARC768
combined3-seed full-epoch protocol/accounting/summary/curves + published
seed0/1 provenance, matched TF768 combined3-seed protocol/summary/curves +
seed0/1 provenance, stronger1.5x TF protocol/summary/curve/budget, EMA
paired-wins nuance, matched TF token/BPC split, strong-reference win,
width384->768 gain, context8 dominance, and speed JSON/ratios.

## Limits

Same64MiB downloaded prefix (32MiB train split; larger48MiB only pilot here);
width768 full n=3 but lr4e-4 whereas validation favors lr8e-4; no
frontier-scale LM available locally; stronger GPT is 1.5x-width768 budget, not
a frontier model; GPU speed still TF-faster.
