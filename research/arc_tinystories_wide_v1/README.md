# Width384/512 multi-seed follow-up: validation sigma tuning and matched-GPT comparison on 64MiB TinyStories train prefix

Follow-up addressing the two limitations of `research/arc_tinystories_train64_v1`:
width384 had only one seed and used sigma_scale0.75 without validation tuning,
and width512 had only one seed. Same fixed data: real TinyStoriesV2-GPT4-train
64MiB byte-range prefix (SHA256
`3de351018966076ad64a13c14f26cd55b26f7d165f2d2e3f39ccb5691b396649`),
train 33,554,432 context8 windows / val 16,777,208 / test 16,777,200, full
epoch once batch4096×8192 updates, top15+unk vocab16, width256/384/512 fixed
Original ARC (`arc/core.py` unchanged, verified torch GPU backend).
All selection used validation only; negative/mixed pilots are preserved.

## Validation-only sigma pilots (25%-epoch = 8,388,608 windows, seed1)

Pilot rows `arc_pilot_*` are preserved (selection used validation only).

| width | sigma_scale | val token | val BPC | test token | test BPC | EMA.99 test tok / BPC |
|---:|---:|---:|---:|---:|---:|---:|
| 384 | 0.50 | **0.66833** | **1.49992** | 0.66052 | 1.51366 | 0.66138 / 1.50572 |
| 384 | 0.75 | 0.66443 | 1.50911 | 0.65674 | 1.54194 | 0.66260 / 1.53098 |
| 384 | 1.00 | 0.65979 | 1.55290 | 0.65808 | 1.56587 | 0.66089 / 1.55625 |
| 512 | 0.50 | 0.66699 | 1.51441 | 0.66101 | 1.51497 | 0.66248 / 1.50806 |
| 512 | 0.75 | 0.66382 | 1.53545 | 0.66138 | 1.53946 | 0.66345 / 1.53498 |
| 512 | 1.00 | 0.66541 | 1.55210 | 0.65869 | 1.57504 | 0.65906 / 1.56937 |

- **sigma_scale0.5 wins validation on both widths** (width384 val0.66833/1.49992
  vs0.75 0.66443/1.50911 and1.0 0.65979/1.55290; width512 val0.66699/1.51441
  vs0.75 0.66382/1.53545 and1.0 0.66541/1.55210). This overturned the
  previous width384 default0.75 and unlocked a large gain.
- Width512 sigma0.5 3-seed 25%-epoch pilots (seeds0,1,2):
  val **0.66581 / BPC1.50922**; test 0.66073 / 1.51840; EMA.99 test
  0.66211 / 1.50921. At1.78x width384 MAC it is lower validation than width384
  sigma0.5 pilot (0.66833/1.49992), so width512 was **not promoted** to full
  epoch (negative/mixed scaling outcome preserved).

## Full-epoch width384 (sigma0.5, seeds0–2) vs matched GPT width384

Full epoch = **33,554,432 unique windows** = batch4096 × 8192 updates.
ARC384 AdamW wd0.01 + cosine lr1e-3->1e-4, FP32. TF_match_H19_w384 (2L d78
ff296, params147,170, MAC2,815,800, matches ARC384 params147,456/MAC2,801,664
within0.2%/0.5%) uses bf16 training + FP32 eval, lr12e-3->1.2e-3. TF w384
seed0 quality result is reused from published `arc_tinystories_train64_v1`
(same data/config); seeds1,2 newly trained here (weights saved).

| model | test token mean +/- sd | test BPC mean +/- sd | val token / BPC |
|---|---:|---:|---:|
| ARC384 simplex15 sigma0.5 raw (n=3) | 0.6876 +/- 0.0025 | 1.3720 +/- 0.0050 | 0.6877 / 1.3804 |
| ARC384 simplex15 sigma0.5 EMA.99 (n=3) | **0.6889 +/- 0.0031** | **1.3615 +/- 0.0030** | 0.6899 / 1.3692 |
| ARC384 simplex15 sigma0.5 EMA.995 (n=3) | **0.6895 +/- 0.0031** | **1.3606 +/- 0.0033** | 0.6910 / 1.3681 |
| TF_match_H19_w384 (n=3, seed0 reused) | 0.6766 +/- 0.0013 | 1.3755 +/- 0.0016 | 0.6825 / 1.3848 |
| TF_strong_H19 (n=1, prior study, 3x ARC256 budget) | **0.6943** | **1.3096** | 0.6957 / 1.3290 |

- **ARC384 sigma0.5 beats the matched width384 GPT Transformer on both test
  metrics across 3 seeds**: EMA.99 +1.23pt token / -0.014 BPC; EMA.995 +1.29pt
  / -0.015 BPC; raw +1.10pt / -0.0035 BPC. **Paired seeds: ARC wins token 3/3
  and BPC 3/3** against TF w384. This is the repo's first clear matched
  parameter/MAC win on both metrics (previous width384 n=1 sigma0.75 lost BPC).
- ARC384 sigma0.5 also improves over prior width256 sigma0.5 EMA.99
  (0.6721/1.4344) by **+1.68pt token / -0.073 BPC** at2.25x params/MAC.
- EMA improves raw 3/3 paired on both token and BPC; EMA.995 has slightly
  better mean token+BPC than EMA.99 (and wins BPC3/3 paired vs.99), but both
  are reported.
- **Stronger 3x-budget H19 (n=1)** 0.6943/1.3096 still beats ARC384 EMA.995
  by +0.48pt token / -0.051 BPC; its params/MAC are 1.327x/1.334x ARC384
  (3x ARC256). Strong model remains ahead on both metrics.
- **Context8-majority baseline 0.7267** still exceeds all neural models
  (strong0.6943, ARC384 EMA.9950.6895, TF w3840.6766); neural BPC 1.31-1.38
  is far below unigram3.611.
- No frontier-scale LM checkpoint/API is available locally; no frontier claim.

## GPU inference speed (`speed_bench_wide.py`, `speed_bench_wide.json`)

Same RTX3080 Laptop GPU, FP32, deterministic test windows, median50
synchronized reps after5 warmups; ARC384 encode+rollout19+decode vs TF w384
padded-L19 forward+argmax. TF weights measured with fresh seeds1,2 (seed0
weights not retained); ARC median over seeds0-2. Batch1: ARC31.041ms vs
TF3.202ms -> **TF 9.69x faster**. Batch512: ARC30.916ms vs TF5.479ms ->
**TF 5.64x faster**. ARC remains far slower; <=0.1x params/MAC and >=3x speed
targets unmet.

## Verification

`verify_tinystories_wide.py` checks frozen core hash, backend equivalence,
data hash/baselines/splits, 8 pilot rows and validation inequalities,
width384 3-seed full-epoch ARC protocol/accounting/summary/curves, TF w384
combined 3-seed protocol including prior-seed0 provenance, paired 3/3
wins, strong/context8 claims, and GPU speed JSON/ratios/inequalities.

## Limits

Same 64MiB TinyStories train prefix (32MiB train split); width512 not
full-epoch; strong TF n=1 with 1.33x ARC384 budget; context8-majority token
still higher; speed still 5.6-9.7x slower; no frontier-scale LM comparison.
