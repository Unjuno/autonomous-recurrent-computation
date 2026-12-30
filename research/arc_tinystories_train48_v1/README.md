# Larger-train 48MiB split of 64MiB TinyStories train prefix: width384 ARC vs matched GPT Transformer

Data-scale extension from `research/arc_tinystories_train64_v1` and
`arc_tinystories_wide_v1`: same real 64MiB TinyStoriesV2-GPT4-train prefix
(SHA256 `3de35101…`, downloaded from the 2,227,753,162-byte train file with
ETag `02e40cc5…`), but repartitioned to a **larger 48MiB train split** while
keeping 8MiB val/test (enough for 8192-window deterministic eval):
- **train 50,331,656 bytes -> 50,331,648 context8 windows** (1.5x prior
  33,554,432 train windows; batch4096 × 12,288 updates full epoch once)
- val 8,388,608 bytes -> 8,388,600 windows; test 8,388,600 -> 8,388,592
  windows; eval subsets8192; top15+unk vocab16.
- Baselines: unigram test `0.1888`/BPC3.625; full-train context8 majority test
  **0.7290** (1,395,068 contexts, 99.06% seen).
- Fixed Original ARC (`arc/core.py` unchanged, verified torch backend), width384
  simplex15 prep4 horizon19 sigma_scale0.5 (validated on the 32MiB train split
  in `arc_tinystories_wide_v1`), FP32, seeds0 only (n=1) full epoch.
- Matched GPT Transformer `TF_match_H19_w384` (2L d78 ff296; params147,170 vs
  ARC147,456; MAC2,815,800 vs2,801,664 within0.2%/0.5%), bf16 train/FP32 eval,
  lr12e-3->1.2e-3, seed0 full epoch. GPU speed of this architecture pair was
  measured in `arc_tinystories_wide_v1` (TF 9.69x/5.64x faster batch1/512).

## Results (`arc_train48_*`)

Full epoch = 12,288 updates × batch4096 = **50,331,648 unique windows**.

| model (seed0, n=1) | params | MAC/pred | val token / BPC | test token | test BPC |
|---|---:|---:|---:|---:|---:|
| ARC384 simplex15 sigma0.5 raw | 147,456 | 2,801,664 | 0.6847 / 1.3691 | 0.6879 | 1.3631 |
| **ARC384 simplex15 sigma0.5 EMA.99** | 147,456 | 2,801,664 | 0.6885 / 1.3526 | **0.6901** | **1.3551** |
| **ARC384 simplex15 sigma0.5 EMA.995** | 147,456 | 2,801,664 | 0.6888 / 1.3512 | **0.6906** | **1.3538** |
| **TF_match_H19_w384** (2L d78 ff296) | 147,170 (0.998x) | 2,815,800 (1.005x) | 0.6843 / 1.3589 | **0.6860** | **1.3574** |

Findings (n=1 each; caution):

- On the larger 48MiB train split, ARC384 EMA.99/995 beats matched TF w384
  on **both** test token (0.6901/0.6906 vs0.6860) and BPC
  (1.3551/1.3538 vs1.3574) by +0.41-0.46pt / -0.0023--0.0036 BPC. Raw ARC
  token wins (0.6879 vs0.6860) but loses BPC (1.3631 vs1.3574), so EMA is
  required for the both-metric win. Margins are small and n=1.
- **Larger train slice helps the matched Transformer more than ARC** vs the
  32MiB train split seed0: TF w384 improves 0.6779/1.3749 ->
  0.6860/1.3574 (+0.81pt, -0.0175 BPC), while ARC384 sigma0.5 EMA.99 goes
  0.6924/1.3581 ->0.6901/1.3551 (-0.23pt, -0.0030 BPC: token drops slightly,
  BPC improves slightly). The ARC margin over matched TF shrinks from
  +1.45pt/-0.0167 BPC to +0.41pt/-0.0023 BPC. Scaling data alone does not
  amplify ARC's advantage; mixed/negative scaling evidence preserved.
- **3x-budget strong H19 (n=1 from prior train64 study)** 0.6943/1.3096
  (1.327x ARC384 params/MAC) still beats ARC48 EMA by +0.37--0.42pt token and
  -0.044--0.045 BPC.
- **Context8 majority 0.7290** token still exceeds all neural models
  (strong0.6943, ARC48 EMA.9950.6906, TF w3840.6860).

## Verification

`verify_tinystories_train48.py`: checks frozen core hash, backend equivalence,
48MiB-train split hash/metadata/baselines, ARC384 full-epoch protocol/accounting/
EMA/summary/curves, TF w384 full-epoch protocol/accounting/summary/curves,
matched budget ratios, ARC EMA both-metric n=1 win over matched TF, raw-vs-TF
BPC loss, larger-slice TF improvement vs32MiB split and shrinking ARC margin,
strong TF and context8-majority dominance.

## Limits

64MiB prefix with larger 48MiB train split (not full 2GB TinyStories train);
one seed (n=1) for both ARC384 and matched TF; sigma0.5 reused from validation
on the 32MiB split rather than re-tuned on this split; no frontier-scale LM
available locally; speed measured on identical architecture pair in the
companion `arc_tinystories_wide_v1` study (not re-measured here).
