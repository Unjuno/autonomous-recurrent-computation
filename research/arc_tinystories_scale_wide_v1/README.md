# Multi-seed larger 48MiB-train scale + width768/512/384 validation pilot follow-up

Addresses the next identified gaps: larger TinyStories train slice with multiple
seeds, and width384/512/768 sigma/EMA validation-only comparison. Uses the
same downloaded real 64MiB TinyStoriesV2-GPT4-train prefix (SHA256
`3de351018966076ad64a13c14f26cd55b26f7d165f2d2e3f39ccb5691b396649`, remote
full2,227,753,162 bytes), fixed Original ARC (`arc/core.py` unchanged, verified
torch backend), top15+unk vocab16.

## 1. Width384/512/768 matched-budget pilot (64MiB prefix, 32MiB train split)

25% or 12.5%-epoch pilot budgets, seed1 for matched-budget comparisons,
validation-only sigma selection; all rows preserved (`arc_pilot*`).

| width | updates/windows | sigma_scale | val token | val BPC | test token | test BPC | EMA.99 test tok/BPC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 384 | 1024 / 4.19M | 0.50 | 0.64722 | 1.58683 | 0.63879 | 1.62053 | 0.63879 / 1.61056 |
| 512 | 1024 / 4.19M | 0.50 | 0.64539 | 1.62093 | 0.63379 | 1.63809 | 0.63586 / 1.63452 |
| **768** | 1024 / 4.19M | **0.50** | **0.65210** | **1.55661** | **0.64490** | **1.57398** | 0.64368 / 1.56934 |
| 768 | 1024 / 4.19M | 0.75 | 0.65173 | 1.58032 | 0.64404 | 1.60082 | 0.64771 / 1.59535 |

- Width768 sigma0.5 (3 seeds0-2, 1024 updates each) validation mean
  **0.65461 / 1.56082**; test0.64662 / 1.57510; EMA.99 test0.64624/1.56994.
  At matched 4.19M-window budget, width768 seed1 validation beats width384
  (+0.49pt token, -0.030 BPC) and width512 (+0.67pt, -0.064 BPC); width384
  beats width512 at this budget. Validation sigma selects0.5 over0.75 at
  width768. Width768 was not promoted to full epoch here (full-epoch width768
  is ~4x width384 compute; preserved as multi-seed pilot positive).
- width768 MAC/prediction =19×768² =11,206,656 (4x width384, 2.25x width512).

## 2. Larger 48MiB train split, width384 sigma0.5, seeds0–2

Same 64MiB prefix repartitioned to **train 50,331,648 windows / val 8,388,600
/ test 8,388,592** (1.5x prior train windows); context8-majority test token
0.7290. Full epoch = batch4096×12,288 updates =50,331,648 windows. ARC384
sigma0.5 seeds0-2 (seed0 reused from published `arc_tinystories_train48_v1`,
seeds1,2 new); matched TF_match_H19_w384 seeds0-2 (seed0 reused, seeds1,2
new). AdamW cosine lr; TF bf16/FP32 eval.

| model (seeds0–2) | test token mean±sd | test BPC mean±sd | val token / BPC |
|---|---:|---:|---:|
| ARC384 sigma0.5 raw | 0.6892 ±0.0020 | 1.3693 ±0.0054 | 0.6858 / 1.3693 |
| **ARC384 EMA.99** | **0.6914 ±0.0017** | **1.3582 ±0.0032** | 0.6886 / 1.3570 |
| **ARC384 EMA.995** | **0.6915 ±0.0010** | **1.3570 ±0.0032** | 0.6886 / 1.3553 |
| **TF_match_H19_w384** (n=3, seed0 reused) | 0.6850 ±0.0017 | 1.3618 ±0.0130 | 0.6811 / 1.3659 |
| **TF_strong_H19** (n=1, same48MiB split) | **0.6959** | **1.3128** | 0.6941 / 1.3035 |

- **ARC48 n=3 EMA beats matched TF48 n=3 on both mean test metrics**: EMA.99
  +0.65pt token / -0.0036 BPC; EMA.995 +0.66pt / -0.0048 BPC. Paired seeds:
  token **3/3**, BPC **2/3** (seed1 TF BPC1.3516 beats ARC EMA1.3615; seed0,2
  ARC wins). Mean BPC win is narrow/mixed at paired level. Raw ARC wins token
  3/3 but loses mean BPC (1.3693 vs1.3618), so EMA is needed for the mean
  both-metric win.
- EMA improves raw 3/3 paired both metrics; EMA.995 slightly better mean
  token+BPC than .99 (paired BPC3/3, token2/3).
- **Scaling 32MiB→48MiB train split (n=3 both)**: ARC384 sigma0.5 EMA.99
  improves 0.6889/1.3615 -> **0.6914/1.3582** (+0.25pt/-0.0033 BPC), while
  matched TF w384 improves 0.6766/1.3755 -> **0.6850/1.3618**
  (+0.84pt/-0.0137 BPC). Thus ARC still wins mean both but its matched margin
  shrinks on both metrics (token +1.23pt -> +0.65pt; BPC -0.0140 ->
  -0.0036), and BPC paired wins drop from3/3 to2/3. Data scaling helps TF more.
- **Strong TF H19 on same48MiB split (n=1)** reaches **0.6959/1.3128** and
  beats ARC48 EMA.995 by +0.44pt token / -0.044 BPC (params/MAC 1.327x/1.335x
  ARC384). Strong-model lead remains.
- **Context8-majority 0.7290** token still exceeds all neural models
  (strong0.6959, ARC48 EMA.9950.6915, TF w3840.6850).

## GPU inference speed (fresh `speed_bench_scale48.py`)

Fresh seeds1,2 weights for ARC384/TF w384 and strong seed0; RTX3080 Laptop,
FP32, e2e deterministic windows, median50 synchronized reps after5 warmups.
Batch1: ARC8.357ms vs TF w3840.945ms (**TF 8.85x faster**), strong0.938ms
(**8.91x**). Batch512: ARC8.695ms vs TF w3845.366ms (**1.62x faster**),
strong5.031ms (**1.73x**). Absolute latencies/ratios vary with GPU/clock
state vs prior studies (previous run measured5.64x at batch512), but TF is
still faster in every fresh pair; ARC has no speed advantage and the >=3x ARC
speed target is unmet.

## Verification

`verify_tinystories_scale_wide.py`: **26/26 PASS**. Checks frozen core hash,
backend equivalence, 48MiB data baselines, all4 width-scaling pilot tags
(1024 updates/matched budget), validation sigma0.5 selection and width768
>width384>width512 inequalities, ARC48/TF48 combined3-seed protocol +
published seed0 provenance (rows/curves), summaries/curves, strong TF48
protocol/results, EMA/paired wins, scaling margins vs32MiB n=3, context8
dominance, and speed JSON/ratios.

## Limits

Same64MiB downloaded prefix (not full2GB TinyStories train); width768/512/384
cross-width comparison is 12.5%-epoch pilot (width384 full multi-seed exists
in `arc_tinystories_wide_v1`); larger48MiB train split multi-seed is width384
only; no frontier-scale LM available locally; GPU speed architecture measured
in companion studies unless re-benched here.
