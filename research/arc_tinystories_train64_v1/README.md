# 64MiB TinyStories V2 train prefix full-epoch: code/sigma/EMA/width-tuned Original ARC vs matched & strong GPT Transformer

Scale-up beyond the 22.5MB TinyStories V2 valid file: this study downloads a
**64MiB (67,108,864-byte) prefix of the real TinyStoriesV2-GPT4-train file**
and uses the entire prefix split into train/val/test. Fixed Original ARC
(`arc/core.py` unchanged, text SHA256
`888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597`) is trained
through the verified PyTorch GPU backend
(`research/arc_language_scale_v1/arc_core_torch.py`, equivalence <=1.3e-15).
Studies fixed output codes including new **simplex31 [31,4,16]**, NLL sigma
temperature, EMA decay, batch/updates, and bigger-width arms; validation-only
selection; all negative/mixed results preserved.

## Data (`tinystories_data_train64.py`, `data_baselines.json`)

- Source: HuggingFace `roneneldan/TinyStories` `TinyStoriesV2-GPT4-train.txt`
  (remote full 2,227,753,162 bytes; HTTP/LFS ETag sha256
  `02e40cc51c59a4bc6c51bd7bc9acda4316e208745be060558eaf500cd14e9f96`).
  Local gitignored `research/arc_lm/data/tinystories_v2_train_prefix64m.txt`
  is the fixed byte-range prefix bytes 0..67,108,863, SHA256
  `3de351018966076ad64a13c14f26cd55b26f7d165f2d2e3f39ccb5691b396649`.
- Entire 64MiB prefix split: **train 33,554,440 bytes -> 33,554,432
  context8 windows**; val 16,777,216 -> 16,777,208 windows; test 16,777,208
  -> 16,777,200 windows; deterministic 8192-window eval subsets.
- **Full epoch = all 33,554,432 train windows once** via deterministic
  permutation without replacement; batch4096 -> **8192 updates** (1.6384x the
  prior full22 20,480,000 windows; batches 2048/4096/8192 divide exactly).
- Vocab 16 = top15 train bytes + `<unk>`; fixed 4-bit input code per context
  token -> 32 bipolar coords. Fixed output codebooks: `binary4`, `gray4`,
  `ecc8` RM(1,3) (8b, dmin4), **`simplex15` [15,4,8] (15b, dmin8)**,
  **`simplex31` [31,4,16] (31b, dmin16, new)**, `onehot16`,
  `ecc8_gray4` (12b), `ecc8_simplex15` (23b).
- Fixed-code Gaussian NLL uses `sigma2 = 0.125 * out_bits * sigma_scale`
  (fixed external loss-temperature hyperparameter).
- Baselines: unigram test token **0.1934** / BPC3.611; full-train context8
  majority test token **0.7267** (98.62% test contexts seen; 1,196,057
  contexts).
- ARC width256 params **65,536**; horizon = prep + out_bits; MAC/prediction =
  horizon × width². Primary simplex15 prep4 horizon19 -> MAC **1,245,184**;
  ECC8 prep4 horizon12 -> 786,432; simplex31 prep4 horizon35 -> 2,293,760.

## 25%-epoch pilots (8,388,608 windows = quarter of full train epoch, seed0)

Validation-only selection; all rows preserved in `arc_pilot_*_runs.csv` /
summary JSON. Primary seq length/horizon/code/sigma/width chosen from these.

| pilot arm | width / code / horizon | batch×updates | sigma scale | val tok | val BPC | test tok | test BPC | EMA.99 test tok / BPC | EMA.995 test tok / BPC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ecc8 baseline | 256 / ecc8 / h12 | 4096×2048 | 1.0 | 0.6486 | 1.8022 | 0.6443 | 1.8013 | 0.6472 / 1.7891 | 0.6460 / 1.7917 |
| simplex15 sigma1.0 | 256 / simplex15 / h19 | 4096×2048 | 1.0 | 0.6554 | 1.5700 | 0.6465 | 1.5945 | 0.6469 / 1.5784 | 0.6458 / 1.5815 |
| **simplex15 sigma0.5** | 256 / simplex15 / h19 | 4096×2048 | **0.50** | 0.6584 | **1.5307** | 0.6500 | 1.5477 | 0.6517 / **1.5341** | 0.6499 / 1.5382 |
| simplex15 sigma0.75 | 256 / simplex15 / h19 | 4096×2048 | 0.75 | **0.6588** | 1.5426 | **0.6515** | 1.5556 | **0.6519** / 1.5470 | 0.6514 / 1.5514 |
| simplex31 sigma0.75 | 256 / simplex31 / h35 | 4096×2048 | 0.75 | 0.6484 | 1.5862 | 0.6366 | 1.6171 | 0.6400 / 1.6024 | 0.6392 / 1.6087 |
| b2048 sigma0.75 | 256 / simplex15 / h19 | 2048×4096 | 0.75 | 0.6566 | 1.5441 | 0.6454 | 1.5643 | 0.6483 / 1.5474 | 0.6487 / 1.5487 |
| width384 lr1e-3 | 384 / simplex15 / h19 | 4096×2048 | 0.75 | **0.6655** | 1.5181 | 0.6559 | 1.5369 | 0.6578 / 1.5253 | 0.6581 / 1.5277 |
| width512 lr5e-4 | 512 / simplex15 / h19 | 4096×2048 | 0.75 | 0.6620 | 1.5321 | 0.6594 | 1.5343 | 0.6583 / 1.5256 | 0.6582 / 1.5289 |

Pilot findings:

- **Output code:** simplex15 beats ECC8 H12 on both raw test token
  (0.6500 vs 0.6443) and BPC (1.5477 vs 1.8013; -0.254) at 1.583x MAC;
  val BPC improves 1.8022 -> 1.5307, val token 0.6486 -> 0.6584.
- **NLL sigma temperature:** scale0.5 dominates default 1.0 on all four raw
  metrics (val token +0.30pt, val BPC -0.039, test token +0.35pt, test BPC
  -0.047) and EMA improves to 0.6517/1.5341. Scale0.75 has +0.04pt higher val
  token than0.5 but worse val BPC (+0.012), test BPC (+0.008) and EMA BPC
  (+0.013): mixed; validation composite (token near tie, BPC better) selects
  **scale0.5** for the primary width256 main run (different from full22 where
  0.75 was selected; corpus/data split changes optimum).
- **New stronger code simplex31 [31,4,16] H35 is negative:** val 0.6484/1.5862
  and test 0.6366/1.6171, worse than simplex15 H19 on both at 1.842x MAC.
  Longer code/horizon does not help on this task.
- **Batch/updates:** batch2048×4096 (2x updates) is ~16% faster per epoch but
  worse on val token+BPC (and test token) than batch4096×2048 at equal windows;
  negative despite speed. batch4096 retained.
- **Bigger-width arms (validation-only selection):**
  width384 lr1e-3 sigma0.75 improves val token 0.6588->0.6655 and val BPC
  1.5426->1.5181 vs width256 sigma0.75 at 2.25x params/MAC; width512 lr5e-4
  has higher test raw token 0.6594 but worse val token/BPC (0.6620/1.5321)
  than width384 and near-identical EMA BPC at 1.78x width384 MAC. Validation
  selects width384 as the bigger-width arm; width512 pilot retained (mixed).
  A one-seed full-epoch width384 arm is trained to check whether the pilot
  gain survives full data.
- **EMA decay:** EMA.99 beats EMA.995 on both test token and BPC in 6/8 arms
  (ecc8, simplex15 sigma0.5/0.75/1.0, simplex31, width512); b2048 and
  width384 are mixed (0.995 token slightly better, 0.99 BPC better). EMA.99
  remains primary; both are reported.

## Full-epoch main results (`arc_train64_*`)

Full epoch = 8192 updates × batch4096 = **33,554,432 unique windows** (entire
train split once). ARC AdamW wd0.01 + cosine lr, seeds0-2 for width256 and
seed0 for width384; TF match seeds0-2, TF strong seed0, TF width384 seed0.
ARC FP32; TF bf16 mixed-precision training with FP32 eval. TF lr tuned with
short validation probes on this same 64MiB data: match lr12e-3->1.2e-3 beat
lr6e-3; strong lr6e-3 beat lr12e-3; w384 lr12e-3 beat lr6e-3.

| model | params (ratio vs ARC256) | MAC/pred (ratio vs ARC256) | test token mean +/- sd | test BPC mean +/- sd |
|---|---:|---:|---:|---:|
| ARC256 simplex15 sigma0.5 raw | 65,536 | 1,245,184 (1.0x) | 0.6679 +/- 0.0037 | 1.4511 +/- 0.0042 |
| ARC256 simplex15 EMA.99 | 65,536 | 1,245,184 (1.0x) | 0.6721 +/- 0.0029 | 1.4344 +/- 0.0036 |
| ARC256 simplex15 EMA.995 | 65,536 | 1,245,184 (1.0x) | 0.6719 +/- 0.0032 | 1.4332 +/- 0.0033 |
| **ARC384 simplex15 sigma0.75 raw (n=1)** | 147,456 (2.25x) | 2,801,664 (2.25x) | 0.6791 | 1.3977 |
| **ARC384 simplex15 EMA.99 (n=1)** | 147,456 (2.25x) | 2,801,664 (2.25x) | **0.6835** | **1.3867** |
| ARC384 simplex15 EMA.995 (n=1) | 147,456 (2.25x) | 2,801,664 (2.25x) | **0.6841** | **1.3857** |
| **TF_match_H19** (2L d56 ff160) | 65,240 (0.996x) | 1,255,520 (1.008x) | **0.6748 +/- 0.0030** | **1.3968 +/- 0.0039** |
| **TF_match_H19_w384** (2L d78 ff296, n=1) | 147,170 (2.246x; 0.998x ARC384) | 2,815,800 (2.261x; 1.005x ARC384) | 0.6779 | **1.3749** |
| **TF_strong_H19** (2L d92 ff328, 3x budget, n=1) | 195,620 (2.985x) | 3,740,720 (3.004x) | **0.6943** | **1.3096** |

Validation (8192 windows) means: ARC256 EMA.99 0.6758 / 1.4320; ARC384 EMA.99
0.6851 / 1.3921; TF match 0.6796 / 1.4042; TF w384 0.6842 / 1.3817; TF strong
0.6957 / 1.3290.

Findings:

- **Scaling from 22.5MB valid to fresh 64MiB train prefix improves ARC256:**
  from prior full22 simplex15 sigma0.75 EMA.99 0.6694/1.4804 to **0.6721/1.4344**
  (+0.27pt token, -0.046 BPC) at 1.638x train windows (33.55M vs20.48M).
  Sigma0.5 selected on this corpus's validation pilot; EMA improves raw 3/3
  paired seeds on both token and BPC (+0.42pt/-0.0167 BPC for .99).
- **Matched GPT Transformer H19 still wins at width256:** TF 0.6748/1.3968 vs
  ARC256 EMA.99 0.6721/1.4344: **-0.26pt token / +0.038 BPC disadvantage for
  ARC** (raw ARC: -0.37pt/+0.054). Paired seeds: TF wins token **2/3** (seed1
  ARC wins by 0.13pt) and BPC **3/3**. The token gap widened slightly vs
  full22 (-0.09pt) while BPC gap narrowed slightly (0.045->0.038); ARC still
  loses the matched comparison.
- **Bigger width helps ARC (n=1):** full-epoch width384 simplex15 EMA.99
  reaches **0.6835/1.3867** (EMA.995 0.6841/1.3857), improving over width256
  by **+1.14pt token / -0.048 BPC** at 2.25x params and MAC. This is the best
  ARC result in the repo and indicates width scaling is a real lever; caveat
  n=1 and pilot-selected sigma0.75 vs0.5, so between-width and sigma effects
  are not fully isolated (pilot with matched sigma0.75: width384 +0.67pt /
  -0.025 BPC over width256 on validation).
- **At matched width384 budget (n=1 each), the comparison splits:** ARC384
  EMA.99 token **0.6835** beats TF w384 **0.6779** (+0.56pt), but TF w384 BPC
  **1.3749** beats ARC **1.3867** (-0.012). ARC does not win both metrics;
  no overall matched-budget win. TF w384 uses 0.998x ARC384 params and 1.005x
  its MAC.
- **3x-budget strong H19 (n=1)** reaches **0.6943/1.3096**: beats matched H19
  by +1.96pt/-0.087 BPC, ARC256 EMA by +2.22pt/-0.125 BPC, and ARC384 EMA by
  +1.09pt/-0.077 BPC (while using 1.33x ARC384's params/MAC and 2.985x
  ARC256's). Strong reference leads both metrics.
- **EMA decay sensitivity:** on primary width256, EMA.995 has slightly better
  mean BPC (1.43325 vs1.43442; 3/3 paired wins) while EMA.99 has slightly
  better mean token (0.67212 vs0.67192); on width384 n1, EMA.995 is better on
  both (0.68408/1.38566 vs0.68347/1.38669). Both clearly improve raw 1/1 or
  3/3; no universal decay winner.
- **Context8-majority lookup** on the 33.55M train windows reaches **0.7267**
  test token, still above all neural models (TF strong 0.6943, ARC384 EMA
  0.6835, TF w384 0.6779, TF match 0.6748, ARC256 0.6721). Neural BPC
  1.31-1.45 remains far below unigram3.611.
- **No frontier-scale LM checkpoint/API was available locally**, so the
  strongest available comparison is the 3x-budget strong GPT-style Transformer
  above; no frontier-model claim is made.

## GPU inference speed (`speed_bench_train64.py`, `speed_bench_train64.json`)

Same RTX3080 Laptop GPU, FP32, deterministic test windows, median 50
synchronized reps after 5 warmups; e2e includes ARC encode+rollout+decode or TF
padded-L19 forward+argmax.

| batch | ARC model | ARC ms | TF/other ms | speedup |
|---:|---|---:|---:|---:|
| 1 | ARC256 vs TF_match_H19 | 29.461 | 3.196 | **TF 9.22x faster** |
| 1 | ARC256 vs TF_strong_H19 (3x, n1) | 29.461 | 2.959 | **TF 9.96x faster** |
| 1 | ARC384 vs TF_match_H19_w384 (n1) | 33.008 | 3.185 | **TF 10.36x faster** |
| 1 | ARC384 vs TF_match_H19 (lower budget) | 33.008 | 3.196 | **TF 10.33x faster** |
| 1 | ARC384 vs ARC256 (self cost) | 33.008 | 29.461 | ARC256 1.12x faster |
| 512 | ARC256 vs TF_match_H19 | 34.755 | 5.743 | **TF 6.05x faster** |
| 512 | ARC256 vs TF_strong_H19 (3x, n1) | 34.755 | 5.220 | **TF 6.66x faster** |
| 512 | ARC384 vs TF_match_H19_w384 (n1) | 34.526 | 5.483 | **TF 6.30x faster** |
| 512 | ARC384 vs TF_match_H19 (lower budget) | 34.526 | 5.743 | **TF 6.01x faster** |
| 512 | ARC384 vs ARC256 (self cost) | 34.526 | 34.755 | ARC384 1.007x (noise-level same) |

Transformer remains **6-10x faster** on the same GPU; width384 adds ~1.12x
latency at batch1 and is statistically indistinguishable from width256 in
these batch512 medians. ARC has neither quality nor speed advantage;
<=0.1x params/MAC and >=3x speed targets remain unmet.

## Verification

`verify_tinystories_train64.py`: **46/46 PASS**. Checks frozen `arc/core.py`
hash, torch backend equivalence reuse, 64MiB prefix hash/remote metadata/split/
epoch arithmetic, unigram+context8-majority baselines, codebook shapes and
distances (ECC8 d=4, simplex15 d=8, simplex31 d=16), all 8 pilot arms and
positive/negative/mixed outcomes, both full-epoch ARC arms (width256 seeds0-2,
width384 seed0, protocol/sigma/params/MAC/EMA.99+EMA.995/summary/curves),
matched/strong/width384 TF arms (bf16 flag/protocol/summary/curves), budget
ratios (including width384 matched 0.998x/1.005x), TF vs ARC/EMA/strong claims,
context8-majority dominance, and GPU speed JSON rows/ratios/inequalities.

## Limits

Uses a **64MiB prefix of the 2.23GB TinyStoriesV2-GPT4-train file** (32MiB
train split), not the entire 2GB train corpus and not a frontier-scale
language model/corpus. Reduced 16-symbol alphabet, context8 next-symbol task,
width256 main. Main ARC/TF seeds0-2, 3x strong TF reference n=1; bigger-width
arms are 25%-epoch pilots unless noted. Fixed external codebooks/sigma_scale
are task/interface/loss choices, not learned ARC architecture; TF is bf16
trained while ARC is FP32. No frontier/equal-quality superiority claim.
