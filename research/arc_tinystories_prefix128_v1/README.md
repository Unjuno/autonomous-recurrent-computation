# 128MiB TinyStories prefix fresh-split width1024/768 full-epoch multi-seed comparison

Uses the newly acquired **128MiB real TinyStoriesV2-GPT4-train prefix**
(134,217,728 bytes, SHA256
`7fdce72ef72919e8db78cc2580e100b4d0d17702fd70b261978480e8bad1a618`,
remote full2,227,753,162B ETag02e40cc5...). Fresh disjoint slice from the new
bytes64–128MiB region:
- **train** offset64MiB, 16,777,224 bytes -> **16,777,216 windows** = batch4096×4096 updates full epoch once
- val offset83,886,088, 33,554,432 bytes -> 33,554,424 windows; test offset117,440,520, 16,777,208 bytes -> 16,777,200 windows; eval subsets8192.
- Baselines: unigram test `0.1974`/BPC3.607; full-train context8 majority test **`0.71875`** (901,477 contexts,97.67% seen).
- Fixed Original ARC (`arc/core.py` unchanged), exact fast phi backend, width768 simplex15 H19 sigma0.5 lr8e-4 seeds0,1 and width1024 simplex15 H19 sigma0.5 lr6e-4 seeds0,1 (hyperparameters previously validation-selected; no test-label selection).
- Same fresh data matched/strong GPT retrained: TF_match_H19_w768, TF_match_H19_w1024, TF_strong_H19_w768, and strong1024 with validation-selected stable lr. No frontier LM available locally.

## Stronger-TF lr stabilization pilot

Fresh-prefix strong1024 TF lr sweep (seed0, 300 updates, batch4096; earlier
32MiB lr3 collapsed and lr1.5 recovered, so re-tuned on fresh data):
- lr1.5e-3: val0.58936/1.83131, test0.59204/1.82183
- **lr2e-3: val0.58716/1.81787, test0.59692/1.81329**
- lr2.5e-3: val0.58447/1.85367, test0.59094/1.83407
- lr2e-3 selected on validation BPC (val token 0.22pt below lr1.5, BPC 0.0135
  better; test consistent); lr2.5 worse both. Earlier lr3 sweep on this data
  also degraded (test0.5712/1.8941) and is negative.

## Full-epoch results (fresh16MiB train slice, 16,777,216 windows; batch4096×4096)

| model | test token | test BPC | val token / BPC |
|---|---:|---:|---:|
| ARC768 lr8e-4 raw (seeds0,1) | 0.6974 | 1.3233 | 0.6906 / 1.3486 |
| ARC768 EMA.99 | 0.6991 | 1.3097 | — |
| **ARC768 EMA.995** | **0.6987** | **1.3088** | — |
| **TF_match_H19_w768** (seed0) | 0.6936 | 1.3177 | 0.6853 / 1.3416 |
| **TF_strong_H19_w768** (1.5x, seed0) | 0.6956 | **1.2865** | 0.6897 / 1.3195 |
| ARC1024 lr6e-4 raw (seeds0,1) | 0.6993 | 1.3066 | 0.6953 / 1.3317 |
| ARC1024 EMA.99 | **0.7028** | 1.2932 | — |
| **ARC1024 EMA.995** | **0.7022** | **1.2922** | — |
| **TF_match_H19_w1024** (seed0) | **0.7050** | **1.2559** | 0.6986 / 1.2838 |
| TF_strong_H19_w1024 lr2 stabilized (seed0) | 0.7008 | 1.2810 | 0.6909 / 1.3076 |

- Fresh16MiB slice absolute scores are lower than earlier32MiB-train results
  (smaller full epoch); within this fresh slice, **width1024 EMA.995 beats
  width768 EMA.995 by +0.35pt / -0.0166 BPC** at1.78x params/MAC, confirming
  positive width scaling on new data.
- **Width768**: ARC EMA.995 beats matched TF768 on both (0.6987/1.3088 vs
  0.6936/1.3177, +0.51pt / -0.0089 BPC). Strong1.5x TF768 beats ARC BPC
  (1.2865 vs1.3088, -0.0223) while ARC token +0.31pt higher -> split.
- **Width1024**: matched TF1024 (0.7050/1.2559) beats ARC1024 EMA.995
  (0.7022/1.2922) on both (+0.28pt / -0.0363 BPC) and both ARC seeds
  individually. Strong1024 lr2 avoided the earlier lr3 collapse but still
  finished below matched TF1024 (0.7008/1.2810 vs0.7050/1.2559) and beats ARC
  BPC only (ARC token +0.14pt) -> lr stabilization partially successful,
  strong-vs-matched optimization remains unresolved (negative preserved).
- Context8-majority0.71875 token still exceeds all neural models.
- GPU speed fresh weights: batch1 TF match/strong 8.42x/7.91x faster than
  ARC768, 8.57x/8.63x faster than ARC1024; batch512 1.47x/1.30x for width768
  and 1.16x/1.13x for width1024. ARC still has no speed advantage.

## Verification

`verify_tinystories_prefix128.py`: **15/15 PASS** (core hash, fast backend
equiv,128MiB prefix split metadata/baselines, strong lr validation selection,
ARC768/ARC1024 protocol/summary/curves, four same-data TF arms, width scaling,
ARC768 matched win, strong768 split, matched TF1024 double win over both ARC
seeds, stabilized strong1024 partial/negative, context8 dominance, speed JSON/
ratios). `verify_fast_backend.py` PASS; all prior verifiers and all-work pass.

## Limits

Train split is16MiB (fresh region of128MiB prefix) to fit multi-width/multi-seed full epochs; not full128MiB train or2GB corpus. ARC n=2 each width, TF n=1 each; no frontier LM locally.
