# TinyStories 8MB full-epoch: stronger fixed output code (simplex15) ARC vs matched/strong GPT Transformer

Next scale-up from `research/arc_tinystories_full_v1` (2MB slice): same real
TinyStories V2 source, now **8MB prefix** (4x data) with **full-epoch training**
of 7,168,000 unique context8 windows (batch1024 × 7000 updates; same optimizer
step count as the prior 2MB full epoch but 4x windows per update/epoch).
Fixed Original ARC (`arc/core.py` unchanged, text SHA256
`888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597`) trained
through the verified PyTorch GPU backend.

## Data (`tinystories_data_8mb.py`, `data_baselines.json`)

- HuggingFace `roneneldan/TinyStories` `TinyStoriesV2-GPT4-valid.txt`
  (22,502,601 bytes; SHA256 `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d`),
  local gitignored `research/arc_lm/data/tinystories_v2_valid.txt`.
- Fixed 8,192,008-byte prefix: train 7,168,008 -> **7,168,000 context8
  windows**; val/test 512,000 each -> 511,992 windows; eval subsets 8192.
- **Full epoch = all 7,168,000 train windows once** via deterministic
  permutation without replacement; batch1024 -> 7000 updates (batches
  256/512/1024 divide 7,168,000 exactly).
- Vocab 16 = top15 train bytes + `<unk>`; input fixed 4-bit per token -> 32
  bipolar coords; output codewords:
  `binary4`, `gray4`, `ecc8` RM(1,3) (8 bits, dmin4), **`simplex15` [15,4,8]
  (15-bit codewords, pairwise Hamming distance8)**, `onehot16`.
- Baselines: unigram test token **0.1925** (BPC3.614); full-train context8
  majority test token **0.7006** (95.3% test contexts seen; 617,196 contexts).
- Model width256, params65,536; ARC simplex15 prep4 -> horizon19, MAC/pred
  `19*256^2 = 1,245,184` (1.58x ECC8 H12, 2.375x binary4 H8).

## Pilot at 25% of the 8MB epoch (1750 updates × batch1024 = 1.792M windows, seed0)

| arm | output / horizon | MAC/pred | raw test token | raw test BPC | EMA token / BPC |
|---|---|---:|---:|---:|---:|
| gray4 prep4 (lr3e-3) | 4b / h8 | 524,288 | 0.5746 | 2.2847 | 0.5757 / 2.2783 |
| ecc8 prep4 (lr3e-3) | 8b / h12 | 786,432 | 0.6205 | 1.9422 | 0.6240 / 1.9284 |
| **simplex15 prep4 (lr3e-3)** | 15b / h19 | 1,245,184 | **0.6312** | **1.7067** | 0.6287 / 1.6953 |
| simplex15 prep8 (lr3e-3) | 15b / h23 | 1,507,328 | 0.6196 | 1.7390 | 0.6235 / 1.7253 |

- Stronger fixed code **simplex15** improves over ECC8 (token +1.1pt, BPC
  -0.235) at 1.58x MAC; longer prep8 is worse at higher MAC (negative).
- `simplex15` prep4 selected for full-epoch main run.

## Full-epoch main results (`arc_ts8_arc_*`, `arc_ts8_tf_*`)

Full epoch = 7000 updates × batch1024 = **7,168,000 unique windows**, seeds0-2
(strong ref seed0), width256 ARC, AdamW wd0.01+cosine. TF baselines use bf16
mixed-precision training (FP32 eval) for GPU tractability; ARC FP32.

| model | params (ratio vs ARC) | MAC/pred (ratio) | test token acc mean+/-sd | test BPC mean+/-sd |
|---|---:|---:|---:|---:|
| ARC ECC8 H12 (lower MAC) | 65,536 | 786,432 | 0.6434 +/- 0.0025 | 1.8028 +/- 0.0100 |
| ARC ECC8 H12 EMA | 65,536 | 786,432 | **0.6459 +/- 0.0041** | 1.7896 +/- 0.0127 |
| ARC simplex15 H19 | 65,536 | 1,245,184 | 0.6367 +/- 0.0002 | 1.6511 +/- 0.0071 |
| ARC simplex15 H19 EMA | 65,536 | 1,245,184 | 0.6386 +/- 0.0012 | **1.6405 +/- 0.0061** |
| **TF_match_H19** (2L d56 ff160, L19 padded) | 65,240 (0.996x) | 1,255,520 (1.008x) | **0.6652 +/- 0.0033** | **1.4578 +/- 0.0041** |
| **TF_strong_H19** (2L d92 ff328, 3x budget, n=1) | 195,620 (2.985x) | 3,740,720 (3.004x) | **0.6733** | **1.4005** |

Findings:

- Scaling from 2MB→8MB full epoch strongly improves ARC: ECC8 H12 goes from
  60.01%/2.000 to **64.34%/1.803** (+4.33pt, -0.197 BPC) at the same budget.
  New simplex15 H19 gets best ARC BPC **1.651** (EMA 1.6405), but token
  accuracy is 0.67pt below ECC8 at 1.58x MAC: ECC8 is the token-efficiency
  choice, simplex15 the BPC/interface-capacity choice. EMA improves both arms
  with **3/3 paired wins on both token acc and BPC** (ECC8 +0.25pt/-0.013 BPC;
  simplex +0.19pt/-0.011 BPC).
- **Matched GPT Transformer still wins**: vs ARC simplex EMA +2.66 token
  points / -0.183 BPC (raw +2.85/-0.193); vs ARC ECC8 EMA +1.93pt / -0.332 BPC
  (note ECC8 uses 40% less MAC, and even at that lower budget TF H19 wins).
  The gap narrowed again vs prior 2MB full epoch (ARC ECC8 EMA vs TF H12:
  -3.33pt/+0.395 BPC) down to -2.66pt/+0.183 BPC against the matched H19
  Transformer, but ARC still does not win.
- **3x-budget strong H19 (n=1)** reaches 0.6733 / 1.4005: +3.66pt / -0.251 BPC
  over ARC simplex raw, and +0.82pt / -0.057 BPC over matched H19. The stronger
  model is ahead on both metrics.
- Context8-majority lookup on all 7.17M train windows still has higher token
  accuracy (0.7006) than all neural models (TF match 0.6652, strong 0.6733,
  ARC ECC8 0.6459); neural BPC (1.40-1.80) is far below unigram (3.614),
  showing calibrated probability gains beyond argmax memorization.
- Longer prep8 with simplex15 is worse (0.6196 vs 0.6312 pilot) at 1.21x MAC;
  preserved negative. Shared-LR/interface/curriculum negatives from prior
  study remain; EMA is the consistent learning-rule gain here.

## GPU inference speed (`speed_bench_ts8.py`, `speed_bench_ts8.json`)

Same RTX3080 Laptop GPU, FP32, deterministic test windows, median 50
synchronized reps after 5 warmups; e2e includes ARC encode+rollout19+
15-bit decode or TF padded-L19 forward+argmax.

| batch | model | ARC simplex ms | TF/other ms | speedup |
|---:|---|---:|---:|---:|
| 1 | TF_match_H19 | 34.389 | 3.387 | **TF 10.15x faster** |
| 1 | TF_strong_H19 (3x, n1) | 34.389 | 3.370 | **TF 10.20x faster** |
| 1 | ARC ECC8 H12 self-cost | 34.389 | 22.942 | ECC8 1.50x faster |
| 512 | TF_match_H19 | 30.487 | 5.925 | **TF 5.15x faster** |
| 512 | TF_strong_H19 (3x, n1) | 30.487 | 5.248 | **TF 5.81x faster** |
| 512 | ARC ECC8 H12 self-cost | 30.487 | 19.487 | ECC8 1.56x faster |

Transformer is **5-10x faster** than ARC on the same GPU in this recurrent
implementation, and the simplex15 H19 interface costs 1.5x latency over ECC8
H12. ARC has neither quality nor speed advantage; the docs' <=0.1x params/MAC
and >=3x speed targets remain far unmet.

## Verification

`verify_tinystories_8mb.py` checks data hash/prefix/epoch arithmetic,
unigram/context8-majority baselines, pilot positive/negative results, both ARC
full-epoch arms, matched/strong TF arms (bf16 flag/accounting), EMA, budget
ratios, TF dominance, and GPU speed JSON/ratios. **33/33 PASS**.

## Limits

8MB prefix (36% of the 22.5MB TinyStories valid file; not full 22.5MB or 2GB
TinyStories train). 16-symbol reduced alphabet, fixed external codebook
interface, width256, main3 seeds/strong1 seed. GPT baselines use bf16 mixed
precision training (FP32 eval) for GPU tractability; ARC trains FP32. No
frontier-scale language model or frontier performance claim.
