# Width768 sigma0.5 lr8e-4 3-seed full-epoch follow-up

Follow-up to `arc_tinystories_w768_scale_v1`, where validation LR sweep found
lr8e-4 much better than lr4e-4 (pilot val0.66577/1.49855 vs0.65796/1.56389)
but the 3-seed full runs still used lr4e-4. This study trains width768
sigma0.5 **lr8e-4->8e-5** full epoch seeds0,1,2 on the same real 64MiB
TinyStoriesV2-GPT4-train prefix (32MiB train split =33,554,432 context8
windows, full epoch once batch4096×8192 updates, val16,777,208 / test
16,777,200), simplex15 prep4 H19, params589,824/MAC11,206,656, fixed Original
ARC (`arc/core.py` unchanged, verified torch backend) with the exact fast phi
backend (forward/loss diff0.0, grad diff8.88e-16 in prior equivalence check).

## Validation pilot on larger48MiB-train slice

Larger48MiB split (train50,331,648 windows/val8,388,600/test8,388,592) width768
sigma0.5 lr8e-4 seeds0,1,2, 1024 updates (4.19M windows):
- val **0.66033/1.51951**, test raw0.6608/1.5139, EMA.99
  **0.6646/1.5013** (compare same-budget lr4e-4 pilot on this split:
  val0.65015/1.58845, test0.65007/1.58263, EMA.65316/1.57570 -> lr8 improves
  validation +1.02pt / -0.069 BPC on the larger split too).
- EMA.99 test improves raw; paired wins recorded in summary/verifier.
- Sigma0.5 and lr8e-4 chosen by validation only; lr2e-4 was much worse
  (0.63953/1.66886) in prior 32MiB pilot.

## Full-epoch width768 sigma0.5 lr8e-4 (seeds0–2)

Full epoch = batch4096×8192 updates =33,554,432 unique windows; lr8e-4->8e-5
cosine, sigma_scale0.5 validated; seeds0,1,2. References reused from
`arc_tinystories_w768_scale_v1`: matched TF_match_H19_w768 n=3 (0.6967/1.2828,
params588,892/MAC11,227,632) and stronger 1.5x-width768 TF_strong_H19_w768
n=1 (0.7034/1.2619, params884,520/MAC16,853,760).

| model (seeds0–2) | test token mean±sd | test BPC mean±sd | val token / BPC |
|---|---:|---:|---:|
| ARC768 lr8e-4 raw | 0.7023 ±0.0035 | 1.2914 ±0.0050 | 0.7026 / 1.3076 |
| **ARC768 lr8e-4 EMA.99** | **0.7043 ±0.0021** | **1.2812 ±0.0039** | 0.7054 / 1.2977 |
| **ARC768 lr8e-4 EMA.995** | **0.7049 ±0.0022** | **1.2798 ±0.0040** | 0.7061 / 1.2964 |
| TF_match_H19_w768 (prior n=3) | 0.6967 ±0.0006 | 1.2828 ±0.0064 | 0.7004 / 1.2977 |
| TF_strong_H19_w768 (1.5x budget, prior n=1) | 0.7034 | **1.2619** | 0.7014 / 1.2738 |

- **Validation-selected lr8e-4 improves 3-seed full results over lr4e-4**:
  EMA.99 0.7023/1.2944 -> **0.7043/1.2812** (+0.20pt / -0.0132 BPC);
  EMA.995 0.7017/1.2935 -> **0.7049/1.2798** (+0.32pt / -0.0137 BPC).
- **EMA**: .99 and .995 improve raw BPC paired3/3 and token2/3 (one seed raw
  token higher); .995 beats .99 on both means (paired token2/3, BPC3/3).
- **ARC768 lr8 EMA now beats matched TF w768 n=3 on both mean metrics**:
  EMA.99 token +0.75pt / BPC -0.0017; EMA.995 token +0.81pt / BPC -0.0030.
  Paired seeds: ARC token **3/3** for both; ARC BPC wins **1/3** for EMA.99
  and **2/3** for EMA.995. Mean BPC win is narrow and paired-mixed (TF seed1
  BPC1.2901 is much worse, enabling the mean flip); raw ARC wins token but
  still loses mean BPC (1.2914 vs1.2828), so EMA is required.
- **vs stronger 1.5x-width768 TF**: ARC lr8 EMA.995 token **0.7049** now
  slightly beats strong TF **0.7034** (+0.15pt), but strong TF BPC
  **1.2619** still beats ARC **1.2798** (-0.0179) -> split; strong BPC lead
  remains.
- **Larger48MiB validation pilot lr8** improves over lr4 pilot on val
  (+1.02pt / -0.069 BPC: 0.6603/1.5195 vs0.6502/1.5885); EMA.99 beats raw
  three-of-three paired on both metrics, and EMA.99 beats EMA.995 3/3 both on
  that pilot.
- **Context8-majority 0.7267** token still exceeds all neural models
  (ARC lr8 EMA.995 0.7049, strong0.7034, TF0.6967).
- No frontier-scale LM available locally; no frontier claim.

## GPU inference speed (`speed_bench_lr8.py`, `speed_bench_lr8.json`)

ARC lr8 trained seed0–2 weights vs TF_match_H19_w768 same architecture with
random-init weights (same shapes/compute; trained TF weights not retained);
RTX3080 Laptop FP32 e2e median50 synchronized reps after5 warmups. Batch1:
ARC768 8.235ms vs TF0.982ms -> **TF 8.39x faster**. Batch512: ARC768
10.813ms vs TF6.904ms -> **TF 1.57x faster**. ARC has no speed advantage;
>=3x ARC speed target unmet.

## Verification

`verify_tinystories_w768_lr8.py`: **18/18 PASS**. Checks frozen core hash,
fast-backend equivalence, data split/baselines, prior validation LR-selection
ordering (lr8>lr4>lr2), larger48MiB lr8 vs lr4 pilot improvement and EMA wins,
lr8 full-epoch n=3 protocol/accounting/summary/curves, lr8 vs lr4 full gains,
EMA paired wins, matched-TF both-mean-metric win with narrow/mixed paired BPC,
strong1.5x token-win/BPC-loss split, context8 dominance, and speed JSON/
ratios.

## Limits

Same64MiB downloaded prefix (32MiB train split full epoch; larger48MiB only
pilot); matched TF w768 n=3 and stronger 1.5x-width768 TF n=1 references are
reused from published `arc_tinystories_w768_scale_v1` (same data/config), not
retrained; no frontier-scale LM available locally; speed TF matched latency
measured with random-init same architecture (trained weights unavailable).
