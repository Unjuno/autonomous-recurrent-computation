# Wave 29–30 Report (derived architecture; NOT Original ARC)

All results are derived-architecture experiments on enwik8 20MB bytes (seed0 unless
noted); most training runs are 2k steps, batch16 seq64, Adam cosine lr3e-3->3e-4,
EMA0.99. D>315 or MAC>294912 points are over-budget diagnostics, not target claims.

## Wave 29a: extra architecture levers (K2_M2_D315 baseline 2.4531 / 2.3535)

| variant | params | MAC | val_bpc | test_bpc | note |
|---|---:|---:|---:|---:|---|
| K2_M2_D315 baseline | 297,933 | 289,170 | **2.4531** | **2.3535** | reference |
| tanh activation | 297,933 | 289,170 | 2.6158 | 2.5340 | much worse |
| symmetric W | 297,933 | 289,170 | 2.5368 | 2.4328 | worse |
| skew-symmetric W | 297,933 | 289,170 | 2.5424 | 2.4430 | worse |
| row-normalized W | 297,933 | 289,170 | 2.4619 | 2.3557 | slightly worse |
| circulant W | 100,113 | 289,170 | 3.0010 | 2.9400 | much worse at 1/3 params |
| learned feedback readout | 298,248 | 289,800 | 2.4557 | 2.3551 | neutral/slightly worse |
| causal depthwise conv k=4 | 298,061 | 289,266 | 2.4575 | 2.3558 | neutral/slightly worse |
| causal depthwise conv k=8 | 298,189 | 289,394 | 2.4566 | 2.3563 | neutral/slightly worse |
| dense D305 (baseline for cond) | 282,643 | 273,890 | 2.4750 | 2.3717 | smaller D |
| input-conditioned rank-8 modulation D305 | 287,587 | 283,714 | 2.4644 | 2.3608 | improves dense D305 by -0.0106/-0.0109, still worse than D315 best |
| input-cond r6 D315 e_in24 | 297,193 | 294,258 | 2.4716 | 2.3552 | e_in24 hurts; not better than best |

## Wave 29b: scaling extras

### D640 learning-rate scaling (2k, seed0)
| lr | val_bpc | test_bpc |
|---:|---:|---:|
| 1e-3 | 2.3699 | 2.2571 |
| 1.5e-3 | 2.3577 | 2.2403 |
| **2e-3** | **2.3507** | **2.2337** |
| 3e-3 (default) | 2.3590 | 2.2532 |

Optimal lr at D640 is ~2e-3, not the 3e-3 tuned at D240-315; lr scaling matters.

### D640 token scaling & multi-seed checks
- D640 5k steps lr3e-3: **2.2232 / 2.1166** (2k: 2.3590/2.2532; still improving strongly).
- D128 3 seeds: 2.7846/2.7015, 2.7802/2.6921, 2.7795/2.6892 (mean 2.7814/2.6943).
- D640 3 seeds: 2.3590/2.2532, 2.3587/2.2474, 2.3569/2.2567 (mean 2.3582/2.2524).
- K2 with extra inner step D315 (I=3; params 297,933, MAC 388,395 > target): 2.4721/2.3581 -> worse than K2 I=2 at fixed params.

### TF reference with cosine+EMA schedule (L2 ff=2d ctx64, 2k)
| config | val_bpc | test_bpc |
|---|---:|---:|
| TF d96 lr3e-3 cosine+EMA | 2.8813 | 2.8169 |
| TF d192 lr3e-3 cosine+EMA | 2.6612 | 2.5789 |
| TF d384 lr3e-3 cosine+EMA | 3.1279 | 3.0529 (lr too high) |
| TF d384 lr1e-3 cosine+EMA | 2.5917 | 2.4983 |
Wave 28 TF const lr1e-3: d96 3.0906/3.0297, d192 2.7991/2.7157, d384 2.6475/2.5597.
TF schedule/lr tuning improves small sizes, but K2 remains far lower at matched MAC
(e.g., K2 D384 2.4266/2.3204 at 414k/405k vs TF d192 2.6612/2.5789 at 705k/688k).

## Wave 30a: KV-cache-aware decode benchmark (`kv_decode_bench_v1.json`)
Context budget 64 = prompt 32 + decode 32, batch1, random weights, K2_M2_D315
persistent mb kernel (reset flag; prefill T=32 reset=1, decode T=1 reset=0, weights
reloaded per decode launch) vs TF d384 L2 ff1024 ctx64 eager with verified manual KV cache.
- Correctness: our prefill diff 6.0e-7, decode diff 5.8e-7; TF cached prefill 1.1e-4, decode 1.4e-4.
- Timings (median / min): our prefill 0.884ms; our 32 decode steps 1.979ms;
  TF prefill 1.855/1.423ms; TF 32 decode steps 46.345/36.798ms.
- **Total pipeline speedup 14.46x median / 12.94x min**; decode-only **23.40x median / 18.59x min**.
(Directional random-weight benchmark; TF eager KV cache; shared GPU noise.)

## Wave 30b: inference speed scaling (`inference_speed_scaling_v1.json`)
- Context sweep (K2 D315 sb kernel vs TF d384 ctx=1024 eager, batch1 full forward):
  our median 3.29, 6.58, 13.64, 27.27, 32.21ms for T=64..1024; TF median 1.06, 2.02,
  1.29, 2.38, 4.61ms -> our slow single-block sb kernel is 0.09-0.32x TF; negative for
  absolute speed (shared/noisy GPU; TF ctx=1024 has extra pos params).
- Width sweep batch1 seq64: our sb D128 0.409ms, D192 0.696, D315 1.504, D480 3.207,
  D640 5.638; TF d96 1.522, d192 2.048, d384 1.864. Kernel faster at small widths, slower
  than TF at large widths (single-block L2/ILP bound). Negative for large-model speed.

## Wave 30c: long-stream no-reset evaluation (`streaming_eval_v1.json`)
16,384-token test stream, state carried across 256-token chunks without reset vs reset64:
- K2 10k: continuous **2.2942** vs reset64 2.3661 (delta -0.0719); state norm first/last/max 13.6/11.5/19.1 (no drift blowup).
- K3 60k: continuous **2.1859** vs reset64 2.2568 (delta -0.0709); norm 10.3/8.1/17.6.
Long-range state reuse survives 16k-token streaming.

## Wave 30d: frozen-checkpoint formation/probing (`formation_analysis_v1.json`)
- K2 10k W stable ranks [18.1, 30.5] of D=315; W0-W1 cosine 0.013; gamma mean 1.33 (std 0.09).
  State effective rank 16.8; ridge probes (test acc, 1024 positions): current token 0.954,
  previous token 0.747, token lag8 0.113 (majority 0.125), pos mod16 0.070 (majority .0625),
  pos mod64 0.024 (majority .0156).
- K3 60k W stable ranks [21.7, 20.4, 25.2]; pairwise cosine 0.008-0.021; gamma mean 1.24.
  State effective rank 17.8; current token 0.924, previous 0.642, lag8 0.119, pos16 0.071.
Matrices decorrelate and learn low-effective-rank structure; state linearly encodes current
and previous byte strongly, but not raw lag-8 bytes or absolute position (no explicit pos).
This is a final-checkpoint snapshot, not training-dynamics formation.

## Wave 30e: OOD code evaluation (`ood_eval_code_v1.json`)
Enwik8 test vs local repo Python source bytes (1MB cap, seq64 batch16):
- K2 10k: enwik8 2.1237 -> code **5.9917** (gap +3.8679).
- K3 60k: enwik8 2.0148 -> code **6.2972** (gap +4.2825).
Severe out-of-distribution gap; not yet competitive on code/domain shift.

## Wave 30f: synthetic copy diagnostic (`synthetic_copy_v1.json`, `synthetic_copy_v1_k2_10k.json`)
Copy 32 random symbols in seq64; greedy accuracy on copied segment after 2k steps:
- K2_M2_D315: **0.0329** (chance ~1/32; loss stuck at ~3.46 nats = uniform over 32 symbols) after 2k steps.
- TF d128 L2 ff256: **1.000** (perfect) at same 2k steps.
- K2 10k steps: **0.03125** (still exactly chance; loss stuck ~3.465, wall 135.5s) — more steps do not overcome the copy failure; TF remains 1.000.
This is a clear mechanistic weakness: dense recurrence with fixed 2-bias feedback does not
learn in-context copying/induction within the tested training budget while attention does.

## Limits
Single seed (unless noted), one small dataset for training, short 2k steps for most runs,
random-weight timing benchmarks, shared/noisy GPU, derived architectures NOT Original ARC.
Frontier-level quality / 3x full-forward speed / cumulative cross-episode reuse / autonomous
formation remain NOT ACHIEVED or NOT VERIFIED; KV decode speedup is a separate directional
protocol (context64 prompt+decode) from the full-forward 3x target.
