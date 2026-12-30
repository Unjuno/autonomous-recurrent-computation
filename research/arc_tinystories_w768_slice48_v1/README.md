# Width768 lr8e-4 full-epoch on larger48MiB train split with stronger GPT on same data

Full-epoch scale-up to the **larger48MiB train split** of the same real 64MiB
TinyStoriesV2-GPT4-train prefix (SHA256 `3de35101…`, remote2,227,753,162B):
train **50,331,648 context8 windows** (1.5x prior33,554,432), val8,388,600 /
test8,388,592, context8-majority test token0.7290. Full epoch once
batch4096×12,288 updates; top15+unk vocab16; fixed Original ARC
(`arc/core.py` unchanged), width768 simplex15 prep4 H19 sigma0.5,
validation-selected **lr8e-4->8e-5**, exact fast phi backend (equiv fwd/loss
0.0, grad8.88e-16), seeds0,1 (wall ~???s/seed). Matched and stronger GPT
Transformers are **retrained on the same48MiB train split**: matched
`TF_match_H19_w768` (params588,892/MAC11,227,632, lr6e-3, seed0) and
stronger1.5x `TF_strong_H19_w768` (params884,520/MAC16,853,760, lr3e-3,
seed0), bf16 train/FP32 eval. No frontier-scale LM available locally.

## Results (`arc_w768_s48_*`)

ARC768 lr8e-4 full epoch on larger48MiB split (seeds0,1; walls1171.0s/1159.5s):
raw test **0.7030 ±0.0012 / BPC1.2873 ±0.0056**; EMA.99
**0.7051 ±0.0026 / 1.2809 ±0.0035**; EMA.995
**0.7054 ±0.0033 / 1.2796 ±0.0036** (val raw0.7027/1.2837, EMA.99
0.7058/1.2741, EMA.9950.7060/1.2728). EMA improves raw pair token/BPC2/2 on
both arms; EMA.995 vs.99 paired token1/2, BPC2/2.

Matched/strong GPT on the **same48MiB train split** (retrained here,
bf16 train/FP32 eval):
- **TF_match_H19_w768 seed0**: **0.7051 / BPC1.2649** (val0.7029/1.2489),
  params588,892/MAC11,227,632 (0.998x/1.002x ARC768), wall674.2s.
- **TF_strong_H19_w768 (1.5x budget) seed0**: **0.7034 / BPC1.2565**
  (val0.7096/1.2504), params884,520/MAC16,853,760 (1.50x params/MAC),
  wall739.4s.

Findings:

- **Larger48MiB data helps matched TF far more than ARC**: TF_match w768
  improves from32MiB `0.6967/1.2828` to48MiB **`0.7051/1.2649`**
  (+0.83pt / -0.0180 BPC), while ARC lr8 EMA.995 barely moves
  `0.7049/1.2798 -> 0.7054/1.2796` (+0.06pt / -0.0002 BPC).
- **Matched comparison**: TF `0.7051/1.2649` beats ARC raw on both
  (0.7030/1.2873). ARC EMA.995 token is only +0.037pt higher (paired ARC
  token wins1/2, seed0 loses), while BPC is worse by **+0.0147** (paired BPC
  0/2). No overall win; the earlier 32MiB near-tie/large-data trend does not
  hold at48MiB.
- **Stronger1.5x TF** `0.7034/1.2565` beats ARC48 EMA.995 BPC by **-0.0231**;
  ARC token is +0.21pt higher -> split, strong BPC lead grows (vs32MiB strong
  BPC gap -0.0179).
- Context8-majority0.7290 still exceeds all neural models.
- GPU speed (fresh trained weights): batch1 ARC7.722ms vs TF match0.862ms
  (**TF 8.96x faster**), strong0.947ms (**8.16x**); batch512 ARC12.086ms vs TF
  match6.968ms (**1.73x**), strong7.327ms (**1.65x**). ARC no speed advantage.

## Verification

`verify_tinystories_w768_slice48.py`: **18/18 PASS**. Checks frozen core hash,
exact fast backend equivalence, 48MiB metadata/baselines, ARC768 lr8 2-seed
full-epoch protocol/summary/curves, same-data matched/strong TF protocol/
summary/curves, EMA paired wins, matched-TF BPC loss/paired results, strong
BPC gap, 32→48MiB scaling (TF +0.83pt/-0.0180 BPC vs ARC +0.06pt/-0.0002),
context8 dominance, and speed JSON/ratios.

## Limits

64MiB prefix with larger48MiB train split (not full2GB train); ARC768 and
matched TF each one or two seeds (compute ~19min/ARC seed, ~11-13min/TF seed);
no frontier-scale LM available locally; speed measured single GPU.
