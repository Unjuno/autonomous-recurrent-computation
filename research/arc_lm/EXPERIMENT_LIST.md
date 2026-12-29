# 実験リスト（Train-Then-Compress + 機構発見）

作成: 2026-12-28。全実験をリスト化し、進捗を追跡する。

## Phase 1: 教師モデル品質上限（GPU）

| # | 実験 | 状態 | 結果 |
|---|---|---|---|
| E1-1 | w2048 cosine 40k (teacher) | ✅ 完了 | val 1.9923/test 1.8291, wall 10115.5s, checkpoint 保存済み |
| E1-2 | w1024 cosine 40k (teacher) | 🔲 未実行 | — |

## Phase 2: 蒸留（Knowledge Distillation）（GPU）

| # | 実験 | 状態 | 結果 |
|---|---|---|---|
| E2-1 | w2048→w512 distill 20k (T=2.0, α=0.5) | 🔄 実行中 | — |
| E2-2 | w2048→w320 distill 20k (T=2.0, α=0.5) | 🔄 実行中 | — |
| E2-3 | w1024→w320 distill 20k (T=2.0, α=0.5) | 🔲 未実行 | — |
| E2-4 | w2048→w512 distill 20k (T=4.0, α=0.7) | 🔲 未実行 | 温度・α の影響を検証 |
| E2-5 | w2048→w320 distill 20k (T=4.0, α=0.7) | 🔲 未実行 | — |

## Phase 3: 刈り取り・量子化（GPU/CPU）

| # | 実験 | 状態 | 結果 |
|---|---|---|---|
| E3-1 | Magnitude pruning 50% + fine-tune 5k (w2048 40k) | 🔲 未実行 | — |
| E3-2 | Principled pruning (causal net-contribution) 50% + fine-tune 5k | 🔲 未実行 | — |
| E3-3 | fp16 量子化 + 速度測定 | 🔲 未実行 | — |
| E3-4 | int8 動的量子化 + 速度測定 | 🔲 未実行 | — |
| E3-5 | E3-2 + E3-4 組み合わせ | 🔲 未実行 | — |

## Phase 4: 機構発見（GPU/CPU）

| # | 実験 | 状態 | 結果 |
|---|---|---|---|
| E4-1 | Activation patching on w2048 40k (causal net-contribution) | 🔲 未実行 | — |
| E4-2 | Circuit identification (クラスタリング) | 🔲 未実行 | — |
| E4-3 | Mechanism pooling (共有回路の統合) | 🔲 未実行 | — |
| E4-4 | Activation patching on w1024 cosine 20k | 🔲 未実行 | — |

## Phase 5: 速度ベンチマーク（GPU）

| # | 実験 | 状態 | 結果 |
|---|---|---|---|
| E5-1 | 学習済みモデルでの推論速度実測 (batch1/batch32, seq64, GPU) | 🔲 未実行 | — |
| E5-2 | inner=1 + 量子化 + JIT の組み合わせ速度 | 🔲 未実行 | — |
| E5-3 | KV-cache 付き TF との公平な decode 比較 | 🔲 未実行 | — |

## Phase 6: 追加検証（CPU）

| # | 実験 | 状態 | 結果 |
|---|---|---|---|
| E6-1 | AdamW での step-LM 学習 (w1024 20k) | 🔲 未実行 | PS06 で AdamW が Adam より改善 |
| E6-2 | w2048 40k の 3seed 確認 | 🔲 未実行 | — |
| E6-3 | 普通のパラメーターの次元数を上げる (w4096, w8192) | 🔲 未実行 | char-level では w4096 5k で飽和 |
| E6-4 | H13 KV-cache-free 文脈処理の実測 | 🔲 未実行 | accounting 検証済み、実測なし |
| E6-5 | H15 Looped Transformer 比較 | 🔲 未実行 | minimal pilots のみ |

## Phase 7: 派生アーキ探索 (2026-12-28 追加、詳細は `HP_ARCH_EXPLORATION_LOG.md`)

すべて derived architecture（Original ARC ではない）。特に注記なければ 2000 step, batch16, seq64, seed0 の短期比較。

| # | 実験 | 状態 | 結果 |
|---|---|---|---|
| E7-1 | CUDA graph trainer (`fast_graph_train_v1.py`) | ✅ 完了 | eager と重み差 1e-5 / 最終 loss 差 2.4e-6、D325 2000step 2.8176/2.7311 完全再現、2000step+eval 568s→30s (~19x) |
| E7-2 | multi-matrix cycled dense inner (独立 W_i を inner step で巡回) | ✅ 完了 | lr3e-3 3-seed K3_M3_D240 **2.5073±0.0057 / 2.3989±0.0094** (296,176 params / 234,240 MAC)、K3_M2_D273 **2.5053±0.0013 / 2.3944±0.0020** (289,363 / 293,475)。TF d384 比 params ~0.099x / MAC 0.079-0.0995x |
| E7-3 | LR sweep on K3_M3_D240 | ✅ 完了 | 5e-4 2.7244 → 1e-3 2.5936 → 2e-3 2.5296 → **3e-3 2.5139** → 4e-3 2.5145 → 6e-3 2.5332。10% floor 最良、warmup 効果なし、β変更悪化 |
| E7-4 | 長 horizon (K3_M3_D240 lr3e-3, seed0) | ✅ 完了 | 5k **2.3773/2.2592**、10k **2.3063/2.1949**、20k **2.2489/2.1267**、40k **2.2018/2.0870** (40.96M tokens; 同一トークンの TF 20k lr3e-4 2.1419/1.9978 が上) |
| E7-8 | EMA 0.99 + K3_M2_D273 / 3-seed 5k / 長 horizon | ✅ 完了 | 2k seed0 **2.4968/2.3847**; 5k 3-seed **2.3700±0.0055 / 2.2552±0.0121** (seed0 2.3653/2.2412); 10k seed0 **2.2930/2.1795**; 40k seed0 **2.2052/2.0875**。K3_M3_D240 EMA0.99 2k 3-seed **2.4988±0.0042 / 2.3915±0.0118**、5k 2-seed mean 2.3681/2.2532。EMA0.995/0.98/0.97 = 2.5065/2.5038/2.5050 |
| E7-5 | TF d384 L2 ff1024 ctx64 同一条件参照 | ✅ 完了 | b16 2k lr1e-3 2.6323/2.5353、b16 5k lr1e-3 2.3977/2.2901、b32 5k lr1e-3 2.2824/2.1554、b32 20k lr3e-4 2.1419/1.9978。同 step/batch では本モデルが上、同トークンでは lr 調整済み TF がやや上 |
| E7-6 | アーキ対照 | ✅ 完了 | 行列 tie M1 2.6035/2.4829 vs 独立 M2 2.5052/2.3931 (-0.098/-0.090); residual **3.3235/3.2390**; swish 2.5278/2.4168; feedback2 2.5206/2.4105; K4 2.5244/2.4103; K5 2.6101/2.5001 (lr1e-3); bottleneck head 高 LR で不利; norm none/Layer/relu2 悪化 |
| E7-7 | 速度・目標達成 | ✅ 計測済み（未達） | params≤1/10・MAC≤1/10 は派生モデルで満たす。GPU batch1 seq64 random-weight: mm eager 0.15397 s/batch vs TF d384 0.00221 s/batch (TF 69.7x 速い)、mm CUDA graph 0.00497 s/batch でも TF eager より 2.25x 遅い（TF graph は capture 失敗を JSON に保存）。融合 NVRTC カーネル `fused_mm_inference_v1.py` (max diff 5.36e-7) は batch1 **0.001822 vs TF eager 0.003348 s = 1.84x 高速**、batch32 0.001756 vs 0.003074 s = 1.75x (`inference_speed_mm_kernel_v1.json`)。8-block barrier 版 v2 (diff 5.96e-7) も検証済み (`inference_speed_mm_kernel_v2.json`)。推論速度≥3x は未達、累積再利用・自律形成 NOT_VERIFIED |
| E7-10 | Wave 15 追加対照 | ✅ 完了 | tie_io_M3_D273 3.0010/2.9313 (大幅悪化)、continuous cycle M2_D273 2.6932/2.5991 (悪化)、K4_M4_D216 2.5366/2.4295、feedback0 2.5144/2.4050、wd0.01 2.5112/2.3904、wd0.1 2.5205/2.4098、EMA+wd 2.5009/2.3838、emb_scale 0.5/0.75/1.5 = 2.5000/2.5009/2.5204。5k LR sweep: 1.5e-3 2.3936、2e-3 2.3840、2.5e-3 2.3820、3e-3 2.3773 (3e-3 最良) |
| E7-11 | 失敗・停止 (Wave 15) | 記録済み | `mm_long_v3` M3 EMA 10k が 3 並列中に CUDA illegal memory access → 後続 EMA0.98 5k も連鎖失敗 (val=None JSON 保存); cycle/emb は途中停止。JSON なしの未完は結果扱いしない |
| E7-27 | Wave 31: hybrid fixed-window attention + 機構診断 / TF lr sweep / bf16-fp16 / 64k stream / cross-episode / memory | ✅ 完了（hybrid_w32 が新ベスト、copy/recall は未通過、cross-episode は負） | `hybrid_attn_step_lm_v1.py`: D310 e_in32 M2 I2 rank16 fixed-window attention, params 296,734 / MAC 288,752 (worst steady 289,000) ≤ target。w32 2k seed0 2.4490/2.3437; 3seed 2.4522±0.0029/2.3449±0.0049 (K2 3seed 2.4582/2.3563 を -0.0060/-0.0114 改善); 10k 2.2508/2.1482 (K2 10k 2.2597/2.1532); context seq64/128/256/512/1024 val 2.2774/2.2496/2.1927/2.1634/2.2205, test 2.1236/2.0743/2.0969/2.0598/2.0338。sweep dense_D310 2.4757/2.3643, w8 2.4665/2.3611, w16 2.4559/2.3467, w32 2.4490/2.3437, w64 2.4565/2.3421。synthetic: copy32 hybrid 0.1021 (K2 2k .0329/10k .03125, TF 1.000), recall8 K2 .0698/hybrid .2366/TF .3787。TF lr: d96/192 lr3e-3 best 2.8813/2.6612; d384 lr1e-3 best 2.5917; extra lr1e-3 d96/192 3.2615/2.8728, d384 lr3e-4 2.9547。bf16/fp16 deltas <=0.0002 (K2 2.2757/2.2755/2.2757; K3 2.1724/2.1726/2.1724)。64k stream K2 2.2102 vs reset2.2856 (-0.0755), K3 2.0961 vs2.1738 (-0.0777); cross-episode carry worse +0.0431/+0.0567。memory T64->1024 ours 26.49->27.48MB vs TF 27.22->96.68MB。 |
| E7-25 | Wave 29: 追加アーキテクチャレバー (tanh/sym/skew/row-norm/circulant/learned-fb/conv/input-cond) + scaling extras (lr/long/seed/topology/TF tuned) | ✅ 完了（新レバーは全敗、input-cond は部分改善、lr/schedule scaling の知見） | K2_M2_D315 base 2.4531/2.3535。tanh 2.6158/2.5340, sym 2.5368/2.4328, skew 2.5424/2.4430, row-norm 2.4619/2.3557, circulant 3.0010/2.9400 (100,113 params), learned-fb 2.4557/2.3551, conv4 2.4575/2.3558, conv8 2.4566/2.3563, input-cond r8 D305 2.4644/2.3608 vs dense D305 2.4750/2.3717 (-0.0106/-0.0109, still worse than D315 best), cond r6 D315 e24 2.4716/2.3552。産出: D640 lr1e-3/1.5e-3/2e-3/3e-3=2.3699/2.3577/2.3507/2.3590 (2e-3 best); D640 5k 2.2232/2.1166; D128 3seed 2.7814±0.0028/2.6943±0.0065; D640 3seed 2.3582±0.0011/2.2524±0.0047; K2 I=3 D315 2.4721/2.3581; TF tuned d96/192/384(cos3e-3)=2.8813/2.6612/3.1279, d384 lr1e-3 2.5917/2.4983。 |
| E7-26 | Wave 30: KV decode benchmark / speed scaling / streaming / formation-probe / OOD code / synthetic copy | ✅ 完了（KV decode は高速、他は負の結果も保存） | `kv_decode_bench_v1.json`: context64 prompt32+decode32, K2 persistent kernel vs TF d384 manual KV cache, correctness ≤1.4e-4; ours prefill 0.884ms/32 decode 1.979ms vs TF 1.855/46.345ms median → total **14.46× median (12.94× min)**, decode **23.40× median (18.59× min)** (random weights, separate protocol from full-forward 3×). `inference_speed_scaling_v1.json`: sb kernel context 0.09-0.32× TF (negative), width D128 0.409→D640 5.638ms vs TF d96/192/384 1.522/2.048/1.864ms (noisy). `streaming_eval_v1.json`: K2 16k stream continuous 2.2942 vs reset64 2.3661 (-0.0719); K3 60k 2.1859 vs 2.2568 (-0.0709), state norms stable. `formation_analysis_v1.json`: K2 W stable rank [18.1,30.5], cosine 0.013, state effrank16.8, probe current 0.954/prev 0.747/lag8 0.113/pos16 0.070; K3 ranks [21.7,20.4,25.2], current .924/prev .642. `ood_eval_code_v1.json`: code bpc K2 5.9917/K3 6.2972 vs enwik8 2.1237/2.0148 (gap +3.87/+4.28). `synthetic_copy_v1.json`: K2 2k copy acc 0.0329 (chance) vs TF d128 1.000; K2 10k 追試も 0.03125 (chance のまま)。 |
| E7-24 | Wave 28: scaling 測定 (width / topology×budget / tokens / context / TF reference) | ✅ 完了（滑らかな scaling、K2 が全 scale で最良） | K2 width D64→640: 3.1073/3.0388→2.3590/2.2532 (35,136→1,012,608 params); log10 MAC slope -0.472 (R²=0.922), D≤315 slope -0.633 (R²=0.986)。TF reference d48→384: 3.5455→2.6475 (slope -0.546, R²=0.937) で同予算では ours が大幅に低い。topology s=0.5/0.75/1.0/1.5 全 scale で K2 最良 (s0.5 2.6869, s1.5 2.3920)。tokens 1k→20k: 2.5958/2.5001→2.2068/2.0931 (slope -0.295/decade, R²=0.967)。K2 10k context seq64→1024: 2.2757/2.1237→2.2451/2.0544; fair control seq512 -0.0713/-0.0719, seq1024 -0.0702/-0.0765、first64 diff 0.0。単一seed/2k中心、D>315・s>1 は予算外診断。 |
| E7-22 | Wave 26: frontier topology sweep (K1-K7), K2_M2_D315 新ベスト, lowrank/resnorm 負の結果 | ✅ 完了（K2 新ベスト 3seed 検証済み、他は負） | 2k seed0 同予算: **K2_M2_D315 (297,933/289,170, state315) 2.4531/2.3535; 3-seed mean (seeds0/1/2) 2.4582±0.0044 / 2.3563±0.0040**、K3 anchor 2.4750/2.3615 を val -0.0186/test -0.0103 上回る。frontier: K1_M1_D412 2.5488/2.4445, K3 2.4750/2.3615, K4_M4_D235 2.5101/2.4034, K5_M5_D213 2.5625/2.4520, K6_M6_D197 2.6103/2.5121, K7_M7_D183 2.6420/2.5449。lowrank 8構成は最良 D384 r76 2.6556/2.5606 で dense に +0.18 劣る。preact residual/pre-norm 6構成は 2.4817-2.5517 で全敗。K2 10k (seed0) 2.2597/2.1532 で K3 10k (2.2714/2.1590) より改善 (wall269s)。e_in tradeoff D318/321/323 e24/16/8 は 2.4770/2.4776/2.4981 で全敗。派生/単一seed中心。 |
| E7-23 | Wave 27: K3/K2/K1 融合推論カーネル v5/v6/v7 (NVRTC/Driver, batch1 seq64 vs TF eager) | ✅ 完了（3× は NOT ACHIEVED、正直記録） | v5 初版 (sb 6.6ms) → v6 ILP sb + tight-spin mb (K3 mb 1.70ms min 1.55×/med 2.13×; K2 mb 1.59ms; K1 mb 1.25ms) → v7 cache-line分離 barrier/P調整 (K1 med 2.21× max)。T=64 正しさ diff ≤1.3e-6。最高 min ~1.55×、最高 median ~2.21× で 3× 未達。shared GPU noise 大、KV-cache decode 比較は未実施。 |
| E7-21 | Wave 25: 同予算アーキテクチャ横断比較 (GRU/LSTM/small TF/gated diag/linear attn/delta) | ✅ 完了（dense multi-matrix が圧勝） | 2k, seed0, params<=298368/MAC<=294912: **dense multi-matrix M3 K3 D266 e_in32 (297,590/288,876) 2.4750/2.3615**; GRU2 D160 2.7173/2.6341; GRU1 D256 2.7333/2.6501; GRU1 D240 2.7447/2.6674; GRU3 D120 2.8634/2.7964; LSTM1 D224 2.8751/2.7976; LSTM1 D216 2.9067/2.8406; LSTM2 D136 3.0527/2.9809; LSTM3 D104 3.5381/3.5098; TF d112 L2 ff224 3.0102/2.9390; TF d128 L1 ff320 3.0691/3.0070; TF d128 L1 ff256 3.0904/3.0270; TF d96 L2 ff192 3.0906/3.0297; gated diagonal D900 3.0138/2.9487, D512 2.9288/2.8590; linear attn H8 3.1155/3.0367; delta H4 NaN (lr3e-3)。GRU は 2k 学習 7-10s と速いが品質は dense に +0.24 劣る |
| E7-20 | Wave 24: 60kフル長文脈評価 + 80k warm-restart継続 | ✅ 完了（positive） | 60k held-out raw eval seq64/128/256/512/1024: val 2.1724/2.1592/2.1097/2.0743/2.1294, test 2.0148/1.9707/1.9901/1.9546/1.9290 (batch16,batches16,seed1234; seqごとに窓が異なる)。60k ckpt+20k steps (lr1e-3→1e-4, EMA0.99, wall437s, total 80k=81.92M tokens): seq64 **2.1427/2.0253** (60kから -0.0168/-0.0183; TF20k 2.1419/1.9978 と val ほぼ並び test +0.0275, params/MAC 0.0997x/0.0980x)。80k seq512/1024: **2.0588/1.9370**, **2.1146/1.9092** |
| E7-19 | Wave 23: batch学習効率・250KB低データ・60k文脈外挿 | ✅ 完了 | batch (40.96M tokens): b16/40k **2.1803/2.0484** (740s; 最良), b32/20k 2.1828/2.0649 (721s), b64/10k 2.1919/2.0733 (532s; 速いが悪化)。train 250KB 5k: ours **3.1181/2.9860** vs TF **3.5875/3.4363** (-0.4694/-0.4503; single seed, TF subset lr未調整)。60k ckpt matched-window context: seq512 val 2.1302 vs 2.2076 (-0.0774), test 1.9834 vs 2.0638 (-0.0804); seq1024 val 2.1030 vs 2.1783 (-0.0753), test 2.0092 vs 2.0907 (-0.0816); 最初64位置 logits diff 0.0。速度context scalingは共有GPU負荷でinconclusive (TF eager seq64→512 2.17→2.34ms, v1 kernel 7.45→18.54ms); ≥3x未達 |
| E7-18 | Wave 22: 60k step 学習スケーリング (e32 D266 EMA0.99) | ✅ 完了 | 5k 2.3403/2.2290, 10k 2.2714/2.1590, 20k 2.2214/2.1012, 40k 2.1803/2.0484, **60k 2.1595/2.0436** (61.44M tokens, wall 1083s; 40k から val -0.0208/test -0.0048)。TF b32 20k lr3e-4 2.1419/1.9978 とは 1.5x tokens で +0.0176/+0.0458 劣る。params 297,590 / MAC 288,876 不変 |
| E7-17 | Wave 21: readout token-embedding shortcut (h_read=h+λ tok) | ✅ 完了（全て負の結果） | baseline 2.4750/2.3615 に対し λ=0.25 2.4780/2.3650, λ=0.5 2.4903/2.3772, λ=1 2.4953/2.3879, λ=2 2.5126/2.3969, learnable init0 2.4785/2.3635 (learned -0.0611), init1 2.4963/2.3862 (learned +0.431)。params 297,590 (learnable 297,591), MAC 288,876 不変。状態 h のみを head に読ませるのが最良 |
| E7-16 | Wave 20: feedback 多チャネル / inner 注入 / seq長学習 | ✅ 完了（全て負の結果） | baseline 2.4750/2.3615 に対し fb_k=2 2.4831, fb_k=4 2.4894, fb_k=8 2.4789, fb_k=16 2.4780, inject_each 2.4968, fb4+inject_each 2.4928 (全て悪化)。seq128 で 5k step (10.24M tokens; seq64 10k step と同一トークン) 学習→同一評価: eval64 2.3067/2.1499 vs seq64学習 2.2867/2.1260, eval128 2.2899/2.1120 vs 2.2753/2.0961, eval256 2.2344/2.1393 vs 2.2279/2.1291 で全悪化。1-bit feedback + seq64 学習が引き続き最良 |
| E7-15 | Wave 19: 文脈長外挿と低データ効率 | ✅ 完了（positive evidence、ただし分布内・single seed） | 10k e32 D266 EMA0.99 を seq64 学習のまま評価: seq16 2.5018/2.3144, seq32 2.3960/2.1734, seq64 2.2714/2.1590, seq128 2.2632/2.0983, seq256 2.2321/2.1015, seq512 2.2123/2.0602。同一 512-token 窓・位置64..511で連続状態 vs 64リセット: val 2.2390 vs 2.3052 (-0.0662), test 2.1040 vs 2.1758 (-0.0717)、位置0..63 logits max diff 0.0。TF ctx64 は seq128 で device-side assert (位置埋め込み範囲外)。低データ train 1MB のみ 5k step: ours **2.5098/2.3860** vs TF **2.5780/2.4552** (-0.0682/-0.0692) @ 0.0997x/0.0980x (single seed, TF subset lr 未調整)。`inference_context_extrapolation_v1.json`, `context_extrapolation_fair_v1.json`, `data_eff_v1_*` |
| E7-14 | Wave 18: input-bottleneck 新ベスト上の LR/arch/gate 再チューニング | ✅ 完了（改善なし、負の結果） | baseline e32 D266 lr3e-3/EMA0.99 = 2.4750/2.3615。lr2e-3 2.4912, lr2.5e-3 2.4830, lr3.5e-3 2.4812, lr4e-3 2.4820, wd0.01 2.4751/2.3608 (同等), lrmin1.5e-4 2.4792, z_bias 2.4807, post_bias 2.4797, step_gamma 2.4787, gauss_init 2.4884, EMA0.995 2.4783, EMA0.98 2.4756, clip2 2.4779, gates (h/a/static × 0.95/0.5) 2.4826–2.5238 (すべて悪化)。文献: Kronecker Embeddings/EmByte の入力圧縮、StateHead/Reverb のゲートは本モデルでは不成立。20k long run は **2.2214/2.1012** (20.48M tokens, wall 381s) |
| E7-13 | Wave 17: 融合推論カーネル interleaved 比較 (`inference_speed_compare_v1.py`) | ✅ 計測済み（≥3x 未達） | v3 row-major float4 は max diff 5.36e-7 だが batch1 min 2.395ms で v1 より遅い (負の結果)。7 rounds 交錯 (共有 GPU 外部負荷あり): batch1 min best v1 1.500ms vs TF eager 2.978ms = **1.985x** (v2 mb 1.565ms=1.903x, torch graph 4.288ms, torch eager 145.5ms); median 比 v1 1.319x/v2 1.501x。batch32 min v1 3.123ms vs TF 3.742ms=1.198x (median 1.666x)。結果 `inference_speed_compare_v1.json`。≥3x 未達 |
| E7-12 | **Wave 16: input bottleneck (embedding low-rank factorization)** | ✅ 完了 | e_in=32, D=266, M3 K3, full head, EMA0.99: params 297,590 (0.0997x) / MAC 288,876 (0.0980x); 2k 3-seed **2.4768±0.0025 / 2.3666±0.0059** (旧 best から -0.022/-0.025)、5k **2.3403/2.2290**、10k **2.2714/2.1590** (同一10.24Mトークンの lr調整済み TF b32 5k 2.2824/2.1554 とほぼ同等; val -0.0110/test +0.0036)、40k (40.96M tokens) **2.1803/2.0484** (wall 740s; vs TF b32 20k lr3e-4 2.1419/1.9978 は +0.0384/+0.0506 劣るが旧 M2 EMA 40k 2.2052/2.0875 から -0.025/-0.039)。e_in sweep: e4 2.5610、e8 2.5078、e16 2.4866、e24 2.4832、e28 2.4827、e30 2.4841、e32 **2.4750**、e34 2.4884、e36 2.4802、e40 2.4815、e44 2.4811、e48 2.4852、e64 2.4932、e96 2.4983。head bottleneck 併用は悪化 (e16/eh64 D290 2.4868、e32/eh64 D286 2.4855、e16/eh32 D300 2.4921)。K4_M3_D253_in16_eh64 2.5272、K3_M2_D291_in16_eh64 2.5140。residual_mix 0.05/0.1/0.25 は 2.5019/2.5107/2.5035 で改善なし |

## 優先順位

1. **E1-2**: w1024 40k（教師モデル品質上限）
2. **E2-1/E2-2**: 蒸留（params 0.1x 目標に最も近い）
3. **E4-1**: Activation patching（機構発見の鍵）
4. **E3-2/E3-3**: 削減・量子化（速度改善）
5. **E6-1**: AdamW での step-LM（最適化改善）

## 現在の実行中ジョブ

| ジョブ | 状態 |
|---|---|
| 蒸留 w2048→w512 (PID 22088) | 🔄 実行中 |
| 蒸留 w2048→w320 (PID 5656) | 🔄 実行中 |
---