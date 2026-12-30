# Full 22.5MB TinyStories V2 full-epoch: simplex15/sigma-scaled Original ARC vs matched & strong GPT Transformer

Scale-up from `research/arc_tinystories_8mb_v1` (8MB prefix): here the pipeline
uses the **entire 22,502,601-byte TinyStoriesV2-GPT4-valid.txt file** and trains
for a full epoch of **20,480,000 unique context8 windows** (batch4096 × 5000
updates). Fixed Original ARC (`arc/core.py` unchanged, text SHA256
`888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597`) is trained
through the verified PyTorch GPU backend
(`research/arc_language_scale_v1/arc_core_torch.py`, equivalence <=1.3e-15).
Investigates stronger fixed output codes, longer/shorter prep & horizon,
NLL sigma temperature, EMA decay, LR, and batch/update schedule; all negative
results are preserved.

## Data (`tinystories_data_full22.py`, `data_baselines.json`)

- HuggingFace `roneneldan/TinyStories` `TinyStoriesV2-GPT4-valid.txt`
  (22,502,601 bytes; SHA256
  `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d`), local
  gitignored `research/arc_lm/data/tinystories_v2_valid.txt`.
- Entire file split: train 20,480,008 -> **20,480,000 context8 windows**;
  val 1,000,000 -> 999,992 windows; test 1,022,593 -> 1,022,585 windows;
  deterministic 8192-window eval subsets.
- **Full epoch = all 20,480,000 train windows once** via deterministic
  permutation without replacement; batch4096 -> **5000 updates** (batches
  1024/2048/4096 divide 20,480,000 exactly).
- Vocab 16 = top15 train bytes + `<unk>`; fixed 4-bit input code per context
  token -> 32 bipolar coords. Fixed output codebooks: `binary4`, `gray4`,
  `ecc8` RM(1,3) (8b, dmin4), **`simplex15` [15,4,8] (15b, dmin8)**,
  `onehot16`, `ecc8_gray4` (12b concatenated), `ecc8_simplex15` (23b
  concatenated).
- Fixed-code Gaussian NLL uses `sigma2 = 0.125 * out_bits * sigma_scale`;
  `sigma_scale` is a fixed external loss-temperature hyperparameter (not a
  learned parameter / not architecture).
- Baselines: unigram test token **0.1879** / BPC3.640; full-train context8
  majority test token **0.7184** (97.88% test contexts seen; 976,797 contexts).
- ARC width256 params **65,536**; horizon = prep + out_bits; MAC/prediction =
  horizon × 65,536. Primary ARC simplex15 prep4 horizon19 -> MAC
  **1,245,184**; ECC8 prep4 horizon12 -> 786,432.

## 25%-epoch pilots (5.12M windows = quarter of full epoch, seed0)

All pilot rows are preserved (`arc_pilot_*_runs.csv`); some early pilot runs
were stopped after writing runs.csv so their summary JSON/curves are absent
(rows themselves contain every metric; early rows omit the sigma_scale column
but use default sigma_scale=1.0). Selection used **validation** metrics.

| pilot arm | code / prep -> horizon | batch×updates | sigma scale | val tok | val BPC | test tok | test BPC | EMA.99 test tok / BPC | EMA.995 test BPC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ecc8 baseline | ecc8 / p4 -> h12 | 4096×1250 | 1.0 | 0.6288 | 1.9060 | 0.6305 | 1.8876 | 0.6356 / 1.8722 | 1.8814 |
| simplex15 baseline | simplex15 / p4 -> h19 | 4096×1250 | 1.0 | 0.6367 | 1.6693 | 0.6434 | 1.6528 | 0.6445 / 1.6412 | 1.6513 |
| simplex15 prep2 | simplex15 / p2 -> h17 | 4096×1250 | 1.0 | **0.6410** | 1.6799 | 0.6418 | 1.6685 | 0.6403 / 1.6574 | 1.6658 |
| simplex15 prep6 | simplex15 / p6 -> h21 | 4096×1250 | 1.0 | 0.6345 | 1.6654 | 0.6379 | 1.6430 | 0.6427 / 1.6302 | 1.6393 |
| ecc8_gray4 | ecc8_gray4 / p4 -> h16 | 4096×1250 | 1.0 | 0.6388 | 1.7706 | 0.6425 | 1.7501 | 0.6451 / 1.7353 | 1.7443 |
| ecc8_simplex15 | 23b / p4 -> h27 | 4096×1250 | 1.0 | 0.6344 | 1.6871 | 0.6382 | 1.6749 | 0.6403 / 1.6618 | 1.6728 |
| simplex15 lr2e-3 | simplex15 / p4 -> h19 | 4096×1250 | 1.0 | 0.6387 | 1.6906 | 0.6328 | 1.6858 | 0.6367 / 1.6771 | 1.6858 |
| simplex15 b2048 | simplex15 / p4 -> h19 | 2048×2500 | 1.0 | 0.6390 | 1.6544 | 0.6387 | 1.6374 | 0.6436 / 1.6201 | 1.6232 |
| simplex15 sigma0.25 | simplex15 / p4 -> h19 | 4096×1250 | 0.25 | 0.6346 | 1.6383 | 0.6364 | 1.6190 | 0.6400 / 1.6025 | 1.6133 |
| simplex15 sigma0.5 | simplex15 / p4 -> h19 | 4096×1250 | 0.50 | 0.6371 | **1.6296** | 0.6376 | 1.6085 | 0.6393 / 1.5964 | 1.6064 |
| **simplex15 sigma0.75** | simplex15 / p4 -> h19 | 4096×1250 | **0.75** | 0.6390 | 1.6447 | **0.6494** | 1.6212 | **0.6497 / 1.6094** | 1.6191 |
| simplex15 sigma2.0 | simplex15 / p4 -> h19 | 4096×1250 | 2.0 | 0.6278 | 1.8541 | 0.6276 | 1.8368 | 0.6342 / 1.8253 | 1.8344 |
| ecc8_gray4 sigma0.75 | ecc8_gray4 / p4 -> h16 | 4096×1250 | 0.75 | 0.6362 | 1.7394 | 0.6385 | 1.7050 | 0.6422 / 1.6934 | 1.7038 |
| simplex15 b2048 sigma0.75 | simplex15 / p4 -> h19 | 2048×2500 | 0.75 | 0.6353 | 1.6374 | 0.6414 | 1.6068 | 0.6453 / 1.5907 | 1.5927 |

Pilot findings:

- **Stronger fixed output code:** simplex15 [15,4,8] beats ECC8 H12 on both
  val and test, token and BPC: val token +0.79pt, val BPC -0.237, test token
  +1.29pt, test BPC -0.235, at 1.583x MAC (horizon19 vs12). Positive.
- **NLL sigma temperature (learning rule/loss hyperparameter):**
  `sigma_scale=0.75` dominates default 1.0 on all four raw metrics (val token
  +0.23pt, val BPC -0.025, test token +0.60pt, test BPC -0.032) and raises EMA
  improvements too (test .6497/1.6094). Non-monotonic: scale0.5 gives even
  lower val BPC 1.6296 but lower val token 0.6371; scale0.25 lowers both token
  and BPC; scale2.0 is worse on both metrics (negatives preserved). Scale0.75
  selected on validation balance (best val token among sigma variants and
  better val BPC than baseline); scale0.5 is a BPC-specialist alternative.
- **Longer/shorter prep & horizon:** prep6 H21 is mixed/negative (val token
  -0.22pt, val BPC slightly better -0.004 at 1.105x MAC; test token -0.55pt,
  test BPC -0.010). prep2 H17 has best val token 0.6410 but worse val BPC
  1.6799 and worse test BPC 1.6685 at 0.895x MAC. Combined 23-bit
  ecc8_simplex15 H27 is worse on both val metrics at 1.42x MAC (negative).
  Combined 12-bit ecc8_gray4 H16 is mixed: val token 0.6388 higher than
  simplex15 baseline 0.6367, but val/test BPC much worse (1.771/1.750 vs
  1.669/1.653); with sigma0.75 its BPC improves but token drops. No longer-code
  win over simplex15 H19.
- **LR / batch:** lr2e-3 is worse than lr3e-3 on val BPC and test token/BPC
  (negative). batch2048×2500 (same windows, 2x optimizer updates) improves
  val token/BPC and test BPC vs batch4096×1250, with slightly lower test token
  (mixed); its sigma0.75 variant has best val/test BPC but lower val token
  than b4096 sigma0.75. Primary uses b4096×5000 full-epoch with sigma0.75
  (highest val token among tuned variants); batch effect is reported.
- **EMA decay:** EMA0.99 beats EMA0.995 on default key arms (test token+BPC
  both better for ecc8, simplex15, b2048; see table). EMA0.99 remains primary.

## Full-epoch main results (`arc_full22_*`)

Full epoch = 5000 updates × batch4096 = **20,480,000 unique windows** (entire
file train split once). ARC width256, AdamW wd0.01 + cosine lr, seeds0-2
(strong ref seed0). ARC FP32; TF bf16 mixed-precision training with FP32 eval.

Full epoch = 5000 updates × batch4096 = **20,480,000 unique windows** (entire
file train split once). ARC width256, AdamW wd0.01 + cosine lr, seeds0-2
(strong ref seed0). ARC FP32; TF bf16 mixed-precision training with FP32 eval.
TF lr was tuned in short probes on the same full22 data: match H19
lr12e-3->1.2e-3 beat lr6e-3/lr18e-3/lr24e-3; strong H19 lr6e-3->6e-4 beat
lr12e-3.

| model | params (ratio vs ARC) | MAC/pred (ratio vs primary) | test token mean +/- sd | test BPC mean +/- sd |
|---|---:|---:|---:|---:|
| ARC ECC8 H12 raw (sigma1.0) | 65,536 | 786,432 (0.632x) | 0.6602 +/- 0.0016 | 1.7302 +/- 0.0012 |
| ARC ECC8 H12 EMA.99 | 65,536 | 786,432 (0.632x) | 0.6631 +/- 0.0014 | 1.7166 +/- 0.0013 |
| ARC ECC8 H12 EMA.995 | 65,536 | 786,432 (0.632x) | 0.6631 +/- 0.0013 | 1.7164 +/- 0.0018 |
| ARC simplex15 H19 raw (sigma0.75) | 65,536 | 1,245,184 (1.0x) | 0.6661 +/- 0.0023 | 1.4959 +/- 0.0059 |
| **ARC simplex15 H19 EMA.99** | 65,536 | 1,245,184 (1.0x) | **0.6694 +/- 0.0017** | **1.4804 +/- 0.0028** |
| ARC simplex15 H19 EMA.995 | 65,536 | 1,245,184 (1.0x) | 0.6690 +/- 0.0017 | 1.4808 +/- 0.0024 |
| **TF_match_H19** (2L d56 ff160, L19 padded) | 65,240 (0.996x) | 1,255,520 (1.008x) | **0.6704 +/- 0.0026** | **1.4355 +/- 0.0025** |
| **TF_strong_H19** (2L d92 ff328, 3x budget, n=1) | 195,620 (2.985x) | 3,740,720 (3.004x) | **0.6880** | **1.3426** |

Also on validation (8192 windows): ARC simplex15 EMA 0.6624 / 1.5104; ARC
ECC8 EMA 0.6545 / 1.7466; TF match 0.6652 / 1.4493; TF strong 0.6803 / 1.3776.

Findings:

- **Full 22.5MB data is a large gain for ARC:** ECC8 raw rises from 8MB full
  epoch 0.6434/1.803 to **0.6602/1.730**; simplex15 raw rises from 0.6367/1.651
  to **0.6661/1.496**. Primary ARC simplex15 EMA reaches **0.6694 token /
  1.4804 BPC**, the best ARC result in the repo.
- **Simplex15 now dominates ECC8 on both metrics**, not just BPC: +0.63pt token
  and -0.236 BPC at 1.583x MAC (pilot at 8MB had ECC8 slightly ahead on token;
  at full22 that tradeoff disappears). Sigma_scale0.75 and EMA also contribute
  (pilots; EMA improves raw 3/3 paired seeds on both full-epoch arms: simplex
  +0.33pt/-0.0155 BPC, ECC8 +0.29pt/-0.0136 BPC).
- **Matched GPT Transformer still leads, but only narrowly on token accuracy:**
  TF H19 0.6704/1.4355 vs primary ARC simplex EMA 0.6694/1.4804: **-0.094pt
  token / +0.045 BPC disadvantage for ARC** (raw ARC: -0.43pt / +0.060 BPC).
  Paired seeds: TF wins token **2/3** (ARC EMA wins seed0 by 0.024pt; TF wins
  seed1 by 0.061pt and seed2 by 0.244pt) and BPC **3/3**. The token gap
  collapsed from 8MB full-epoch matched TF -2.66pt to -0.09pt, but ARC still
  loses BPC cleanly and does not beat the matched baseline overall.
- **3x-budget strong H19 (n=1)** reaches **0.6880/1.3426**: +1.76pt/-0.093 BPC
  over matched H19 and +1.86pt/-0.138 BPC over ARC simplex EMA. Strong model
  leads both metrics; n=1 caveat.
- **EMA decay sensitivity is mixed:** on simplex15 EMA.99 beats EMA.995 on
  mean token and BPC (0.66943 vs 0.66899; 1.48042 vs 1.48082; .99 wins 2/3
  paired seeds both); on ECC8 EMA.995 is marginally better on mean both
  (0.66313 vs 0.66309; 1.71636 vs 1.71656; 2/3 paired wins on both). Both
  decays improve raw 3/3 on both arms. No universal decay winner, but large
  EMA gains are robust.
- **Context8-majority lookup** on the full train split reaches **0.7184** test
  token accuracy, still above all neural models (TF strong 0.6880, TF match
  0.6704, ARC simplex EMA 0.6694, ECC8 EMA 0.6631). Neural BPC 1.34-1.73 is
  far below unigram 3.640, showing calibrated probability gains beyond argmax
  memorization.

## GPU inference speed (`speed_bench_full22.py`, `speed_bench_full22.json`)

Same RTX3080 Laptop GPU, FP32, deterministic test windows, median 50
synchronized reps after 5 warmups; e2e includes ARC encode+rollout19+15-bit
decode or TF padded-L19 forward+argmax.

| batch | model | ARC simplex ms | TF/other ms | speedup |
|---:|---|---:|---:|---:|
| 1 | TF_match_H19 | 31.222 | 2.927 | **TF 10.67x faster** |
| 1 | TF_strong_H19 (3x, n1) | 31.222 | 3.099 | **TF 10.08x faster** |
| 1 | ARC ECC8 H12 self-cost | 31.222 | 20.471 | ECC8 1.53x faster |
| 512 | TF_match_H19 | 28.095 | 5.868 | **TF 4.79x faster** |
| 512 | TF_strong_H19 (3x, n1) | 28.095 | 5.266 | **TF 5.33x faster** |
| 512 | ARC ECC8 H12 self-cost | 28.095 | 18.455 | ECC8 1.52x faster |

Transformer is **4.8-10.7x faster** than ARC on the same GPU in this recurrent
implementation; the simplex15 H19 interface costs 1.52-1.53x latency over ECC8
H12. ARC still has neither a quality nor speed advantage; the <=0.1x
params/MAC and >=3x speed targets remain unmet.

## Verification

`verify_tinystories_full22.py`: **41/41 PASS**. Checks frozen `arc/core.py`
text hash and verified torch backend equivalence reuse, full-file hash/splits/
epoch arithmetic, unigram + full-train context8 majority baselines, codebook
shapes and min Hamming distances (ECC8 d=4, simplex15 d=8), all 14 pilot arms
(finite, 25%-epoch windows, selected positive and negative outcomes), both
full-epoch ARC arms (3 seeds, batch4096×5000=20,480,000 windows, full_epoch,
sigma_scale/sigma2, params/MAC, raw+EMA.99+EMA.995 metrics, summary vs runs,
curves), matched/strong TF arms (bf16 flag, protocol, params/MAC, summary vs
runs, curves), budget ratios, paired-seed token/BPC wins, TF/strong/context8
comparative claims, scaling vs 8MB, and GPU speed JSON/ratios/inequalities.

## Limits

Uses the **full 22.5MB TinyStories V2 valid file** (not the 2GB TinyStories
train corpus and not a frontier-scale language model/corpus). Reduced
16-symbol alphabet, context8 next-symbol task, width256. Main ARC/TF seeds
0-2, 3x-budget strong TF reference n=1. Fixed external codebooks and fixed
sigma_scale (tuned on validation pilots) are part of the task/interface/loss,
not new learned ARC architecture; TF is bf16-trained while ARC is FP32.
No frontier/equal-quality superiority claim is made without evidence.
