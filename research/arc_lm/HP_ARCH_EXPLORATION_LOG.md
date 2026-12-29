# Hyperparameter & Architecture Exploration Log (2026-12-28)

目的: これまで「cosine + AdamW + GELU + byte enwik8 + 単一状態 step-LM」の一本道に
限定されていた探索を広げる。パラメータベースの効率（再帰・通信・低ランク遷移）を軸に、
未着手だったハイパーパラメータとアーキテクチャを一括で比較する。

すべて derived architecture（Original ARC ではない）。単一 seed・短期予算 (2,000-3,000 step)
での相対比較であり、frontier 主張ではない。

## 最終統合サマリ (2026-12-28)

本探索の主結果は **複数独立 dense 遷移行列のサイクル (multi-matrix cycled dense inner) +
RMSNorm + 高 LR (3e-3) + CUDA graph trainer**。すべて derived architecture であり、
Original ARC ではなく、frontier 主張でもない。詳細・失敗・途中停止は下記の各 Wave を参照。

### ターゲット予算と結果 (2000 step, 3 seeds, seed0/1/2)
TF d384 L2 ff1024 ctx64 の予算: params 2,983,680 / MAC/token 2,949,120。

| model | params | 比 (≤0.1) | MAC/token | 比 (≤0.1) | val_bpc mean±sd | test_bpc mean±sd |
|---|---|---|---|---|---|---|
| **K3_M3_D240** (3 独立 W, inner3, full untied IO) | 296,176 | 0.0993 | 234,240 | 0.0794 | **2.5073 ± 0.0057** | **2.3989 ± 0.0094** |
| **K3_M3_D240 + EMA0.99** (3 seeds) | 296,176 | 0.0993 | 234,240 | 0.0794 | **2.4988 ± 0.0042** | **2.3915 ± 0.0118** |
| **K3_M2_D273** (2 独立 W を W0,W1,W0 と巡回) | 289,363 | 0.0970 | 293,475 | 0.0995 | **2.5053 ± 0.0013** | **2.3944 ± 0.0020** |
| **K3_M2_D273 + EMA0.99** (2k seed0) | 289,363 | 0.0970 | 293,475 | 0.0995 | **2.4968** | **2.3847** |
| **K3_M3_D266 + input-bottleneck e_in=32 + EMA0.99** (3 seeds, new best) | 297,590 | 0.0997 | 288,876 | 0.0980 | **2.4768 ± 0.0025** | **2.3666 ± 0.0059** |

(± は 3 seed の標本標準偏差 ddof=1)

- seed0 単体の最良: K3_M2_D273 val 2.5052 / test 2.3931、K3_M3_D240 seed2 val 2.5039 / test 2.4097。
  両構成は seed 内でほぼ同等 (差は seed 分散以下)。K3_M3_D240 は MAC を 20% 余らせ、
  K3_M2_D273 は MAC をほぼ使い切る。
- 学習条件: batch16, seq64, Adam (β1=0.9, β2=0.999), cosine lr 3e-3→3e-4,
  clip 1.0, RMSNorm を preactivation z に適用, GELU, feedback 1.0, 直交初期化 W。
  CUDA graph trainer (`fast_graph_train_v1.py`) で 2000 step + eval が ~30-120s。
- 比較参照 (旧ベスト D325_in2_full_rms): 2.8176 / 2.7311 (267k params, 294k MAC, lr5e-4)。
  → 本構成は同一予算内で **val -0.31 / test -0.33 bpc** 改善 (ただし derived 内比較)。
- LR 転用: 単一遷移 D320 inner1 RMS は lr1e-3 で 2.7828/2.6993 (lr5e-4 2.8186 から -0.036 のみ)、
  one-side inner2 D336 は 2.6423/2.5343、full inner2 D325 は 2.6678/2.5624 で、
  高 LR の恩恵は深い inner / multi-matrix ほど大きい。

### 長 horizon (K3_M3_D240, seed0, lr3e-3→3e-4, batch16)
| steps | tokens | val_bpc | test_bpc | wall(s)* |
|---|---|---|---|---|
| 2,000 | 2.05M | 2.5139 | 2.3924 | ~120 |
| 5,000 | 5.12M | 2.3773 | 2.2592 | 216 |
| 10,000 | 10.24M | 2.3063 | 2.1949 | 431 |
| 20,000 | 20.48M | 2.2489 | 2.1267 | 917 |
| 40,000 | 40.96M | 2.2018 | 2.0870 | 668 |

*wall は複数ジョブ並列下の実測 (単独時は 2000 step ~30s)。single seed。

EMA0.99 併用の長 horizon (seed0; K3_M2_D273 は 5k のみ 3-seed):
| config | steps | val_bpc | test_bpc | 備考 |
|---|---|---|---|---|
| K3_M3_D240 + EMA0.99 | 5,000 | 2.3695 (seed0) / 2.3681 (2seed mean) | 2.2510 / 2.2532 | noEMA 2.3773/2.2592 |
| **K3_M2_D273 + EMA0.99** | 5,000 | **2.3653** (3seed mean **2.3700 ±0.0055**) | **2.2412** (mean **2.2552 ±0.0121**) | seeds 0/1/2 = 2.3653/2.3685/2.3761 |
| **K3_M2_D273 + EMA0.99** | 10,000 | **2.2930** | **2.1795** | noEMA 2.2994/2.1862; TF b32 5k lr1e-3 (10.24M tok) 2.2824/2.1554 が +0.0106/+0.0241 上 |
| **K3_M2_D273 + EMA0.99** | 40,000 | **2.2052** | **2.0875** | wall 692s solo; TF b32 20k lr3e-4 (40.96M tok) 2.1419/1.9978 が +0.0633/+0.0897 上 |
| **K3_M3_D266 e_in=32 + EMA0.99** | 5,000 | **2.3403** | **2.2290** | seed0, input-bottleneck new best |
| **K3_M3_D266 e_in=32 + EMA0.99** | 10,000 | **2.2714** | **2.1590** | 10.24M tokens; TF b32 5k lr1e-3 2.2824/2.1554 とほぼ同等 (val -0.0110, test +0.0036) |
| **K3_M3_D266 e_in=32 + EMA0.99** | 20,000 | **2.2214** | **2.1012** | 20.48M tokens, wall 381s solo |
| **K3_M3_D266 e_in=32 + EMA0.99** | 40,000 | **2.1803** | **2.0484** | 40.96M tokens, wall 740s; TF b32 20k lr3e-4 2.1419/1.9978 が +0.0384/+0.0506 上 |
| **K3_M3_D266 e_in=32 + EMA0.99** | 60,000 | **2.1595** | **2.0436** | 61.44M tokens, wall 1083s; 40k から -0.0208/-0.0048。TF 20k (40.96M tok) 2.1419/1.9978 とはトークン数 1.5x で +0.0176/+0.0458 劣る |
| **K3_M3_D266 e_in=32 + EMA0.99 (80k warm-restart)** | **80,000** | **2.1427** | **2.0253** | 60k ckpt + 20k steps (lr1e-3→1e-4, wall 437s); 60k から -0.0168/-0.0183。TF 20k 2.1419/1.9978 と val ほぼ並び test +0.0275 (2x tokens; params/MAC 0.0997x/0.0980x) |

### Transformer d384 比較 (同一 20MB enwik8, vocab256; params 2,983,680, MAC 2,949,120)
| model / run | tokens | val_bpc | test_bpc |
|---|---|---|---|
| TF d384 L2 ff1024 ctx64, b16 2k, lr3e-4 | 2.05M | 2.7932 | 2.7091 |
| TF same, b16 2k, lr1e-3 | 2.05M | 2.6323 | 2.5353 |
| TF same, b16 2k, lr3e-3 | 2.05M | 2.8356 | 2.7688 |
| TF same, b16 5k, lr3e-4 | 5.12M | 2.4854 | 2.3827 |
| TF same, b16 5k, lr1e-3 | 5.12M | 2.3977 | 2.2901 |
| TF same, b16 5k, lr3e-3 | 5.12M | 2.5472 | 2.4580 |
| TF same, b32 5k, lr3e-4 | 10.24M | 2.3798 | 2.2593 |
| TF same, b32 5k, lr1e-3 | 10.24M | 2.2824 | 2.1554 |
| TF same, b32 20k, lr3e-4 (既存) | 40.96M | 2.1419 | 1.9978 |
| **mm K3_M3_D240 2k lr3e-3** | 2.05M | **2.5139** | **2.3924** |
| **mm K3_M3_D240 5k lr3e-3** | 5.12M | **2.3773** | **2.2592** |
| **mm K3_M3_D240 10k lr3e-3** | 10.24M | **2.3063** | **2.1949** |
| **mm K3_M3_D240 20k lr3e-3** | 20.48M | **2.2489** | **2.1267** |

- 同一 step/batch (b16) では 2k/5k とも本モデルが TF を明確に上回る
  (5k lr1e-3 で -0.0204/-0.0309; EMA0.99 M2 5k 2.3653/2.2412 では -0.0324/-0.0489)。
- 同一トークン数 (10.24M) では input-bottleneck e32 D266 10k EMA (2.2714/2.1590) が
  lr 調整済み TF b32 5k (2.2824/2.1554) とほぼ同等 (val -0.0110 / test +0.0036)。
  旧 M2 EMA 10k は 2.2930/2.1795 で TF に +0.0106/+0.0241 劣っていた。
- 同一 step/batch b16 5k: e32 5k 2.3403/2.2290 vs TF 5k lr1e-3 2.3977/2.2901 → -0.0574/-0.0611。
- 同一トークン数 (40.96M) では TF b32 20k lr3e-4 (2.1419/1.9978) が input-bottleneck
  e32 40k EMA (2.1803/2.0484) を +0.0384/+0.0506 上回る (TF は 10x params / 12.6x MAC)。
  input bottleneck なしの M2 EMA 40k (2.2052/2.0875) / M3 noEMA 40k (2.2018/2.0870) からは
  -0.025/-0.039 改善し、差は縮小した。TF を lr 調整すれば差はさらに開く可能性が高い。
- 既存 step-LM w2048 20k lr5e-4 3seed (char-level, 15.5M params, 2.1942/2.0127) は別ユニット
  (bpc の定義が異なる) なので直接比較しない。パラメータは本モデルの ~52x。
- TF は LR {3e-4, 1e-3, 3e-3} のみ、constant LR, AdamW wd0.01。cosine 等は未探索。

### 主要な発見
1. **行列多様性が効く**: 同一 D273/inner3/MAC 293,475 で、単一行列 tie M1 は lr3e-3 で
   2.6035/2.4829、独立 2 行列 M2 は 2.5052/2.3931 (**-0.098/-0.090**)。lr1e-3 では
   2.7318 vs 2.5987 (-0.133)。同一 MAC で W を共有しないことが本質。
2. **高 LR が必須**: K3_M3_D240 は lr5e-4 2.7244 → lr1e-3 2.5936 → lr2e-3 2.5296 →
   **lr3e-3 2.5139** → lr4e-3 2.5145 → lr6e-3 2.5332。最適は ~3e-3。lr floor は 10% が最良
   (min0 2.5190 / min4e-4 2.5374 / min6e-4 2.5264)。warmup 100 は改善なし。
   β1/β2 変更 (0.95/0.99) も悪化 or 同等。
3. **形状**: inner3 K3 が最良。K4 (2.5244 at lr3e-3)・K5 (2.6101 at lr1e-3) は悪化。
   swish 2.5278、feedback2 2.5206、relu2 2.7938 (at lr5e-4)、LayerNorm 2.7487、
   norm なし 2.8460、residual 3.3235 と全て GELU/RMSNorm/feedback1 に劣る。
4. **bottleneck head**: 低 LR では D258/e62 が full D240 に勝つ (lr1e-3 2.5773 vs 2.5936;
   lr2e-3 2.5169 vs 2.5296) が、lr3e-3 では full D240 2.5139 が D258/e62 2.5163 に勝ち、
   同 D240 e113 も test +0.015 悪化。高 LR では full untied IO が最良。
5. **input bottleneck が strong lead**: embedding 256×D を rank e_in に分解 (256×e_in → e_in×D)
   すると埋め込み params が ~61k→~17k に減り、D を 240→266 に拡大できる。e_in=32, D=266, full head +
   EMA0.99 で 2k 3-seed **2.4768±0.0025 / 2.3666±0.0059** (旧 best 2.4988/2.3915 から -0.022/-0.025)、
   5k **2.3403/2.2290**、10k **2.2714/2.1590**。e_in=4/8 は悪化 (2.561/2.508)、e_in 28-48 は
   2.480-2.485 で plateau (e32/e36 3-seed はほぼ同等)。head bottleneck 併用は悪化。
6. **失敗・負の結果**: IO tying (tie_io_D240, step1000 CE 2.2659 vs 1.9495 で停止)、
   residual (3.3235/3.2390)、Tied matrix M1 (2.6035/2.4829)、上記の swish/feedback2/
   LayerNorm/relu2/norm-none/K4/K5/高 LR 6e-3/低 LR 3e-4/5e-4。
   途中停止・CUDA エラー (triple_inner5_D218 の illegal memory access と連鎖失敗) は
   結果を捏造せず「失敗/未完」として記録。

### 目標達成状況 (正直な整理)
- パラメータ ≤ 1/10 (vs TF d384 2,983,680): **満たす** (296,176 = 0.0993x; 289,363 = 0.0970x)。
- 推論 MAC ≤ 1/10 (vs 2,949,120): **満たす** (234,240 = 0.0794x; 293,475 = 0.0995x)。
- KV キャッシュなし: 構造上 yes (状態 D floats のみ; accounting 上の性質)。
- 実測推論速度 ≥ 3x: **未達** (`inference_speed_mm_v1.json`, GPU RTX3080 Laptop, batch1 seq64,
  random weights, random-weight forward 比較): eager は mm 0.15397 s/batch vs TF d384 0.00221 s/batch
  で TF が **69.7x 速い**。mm を CUDA graph capture すると 0.00497 s/batch (eager 比 31x 高速) だが
  それでも TF eager より **2.25x 遅い**。TF の graph capture は今回失敗 (エラーを JSON に保存)。
  融合 NVRTC/Driver-API CUDA カーネル (`fused_mm_inference_v1.py`, PyTorch 出力との max diff 5.36e-7)
  では batch1 **0.001822 s/batch vs TF eager 0.003348 s/batch = 1.84x 高速**、batch32 0.001756 vs
  0.003074 s = 1.75x 高速 (`inference_speed_mm_kernel_v1.json`)。8-block grid barrier 版 v2
  (max diff 5.96e-7) は batch1 0.002025 vs TF 0.003102 s = 1.53x で v1 より遅く、改善せず
  (`inference_speed_mm_kernel_v2.json`)。interleaved 7-round 比較 (`inference_speed_compare_v1.json`)
  では v1 min 1.500 ms vs TF eager min 2.978 ms = **1.985x**、v2 は min 1.902x で、最良でも
  **1.985x で ≥3x 未達** (batch32 は v1 1.198x min / 1.666x med)。
- **アーキテクチャ横断 (Wave 25, 2k, 同予算)**: dense multi-matrix 2.4750 が最良。
  GRU2 D160 2.7173、GRU1 D256 2.7333、LSTM1 D224 2.8751、small TF d112 L2 3.0102、
  gated diagonal (StateHead 風) 2.9288-3.0138、linear attention 3.1155 (delta は NaN)。
  GRU は学習 7-10s/2k と速いが品質は大きく劣る (学習効率と実行/パラメータ効率の trade-off)。
- **追加の負の結果 (Wave 20/21)**: 1-bit feedback を 2/4/8/16 チャネルに増やすと全悪化
  (2.4780-2.4894 vs 2.4750)、embedding を各 inner step に毎回注入すると悪化 (2.4968)。
  readout に raw token embedding を足す shortcut (λ=0.25..2, learnable) も全悪化
  (2.4780-2.5126 vs 2.4750; learnable は λ≈0 へ)。
  seq=128 で 5k step (同一 10.24M tokens、step 半減) 学習は seq64 10k step より全 eval 長で悪化。
- **80k warm-restart**: 60k ckpt から 20k step (lr1e-3→1e-4) で val **2.1427** / test **2.0253**。
  標準 seq64 で TF d384 20k lr3e-4 (2.1419/1.9978) と val はほぼ同等、test +0.0275 (2x tokens)。
  80k model は seq512/1024 の held-out 評価で val **2.0588/2.1146** / test **1.9370/1.9092**
  (60k の 2.0743/2.1294, 1.9546/1.9290 から改善; eval 窓は seq ごとに異なる)。
- **データ以上の汎化の兆候 (Wave 19/23)**: 60k EMA モデルでも 64 token 学習のまま 1024 token まで
  無再学習で状態継続可能 (matched-window reposition64..1023 で val -0.0753 / test -0.0816 bpc;
  位置0..63 logits 完全一致)。train 250KB の極低データでは ours 3.1181/2.9860 vs TF 3.5875/3.4363
  (-0.469/-0.450; single seed, TF subset lr 未調整)。batch32/64 は wall 短縮するが品質は batch16 未満。
- **データ以上の汎化の兆候 (Wave 19)**: 64 token 学習のまま 512 token へ無再学習で状態継続可能。
  同一 512-token 窓・位置 64..511 で連続状態は 64 リセットより val -0.0662 / test -0.0717 bpc 良く、
  最初の 64 位置の logits は完全一致 (max diff 0.0)。par 297,590 / MAC 288,876 / 状態 266 floats のまま。
  低データ (train 1MB のみ 5k step) では ours 2.5098/2.3860 vs TF d384 2.5780/2.4552 (-0.0682/-0.0692)。
  ただし分布内言語での文脈外挿と小データ学習の話であり、真の未知データ生成・frontier 主張ではない。
- 同等品質 frontier 主張: **NO** (TF は 10x 予算、LR/トークン数/step が不一致、single seed 中心)。
- 累積計算再利用・自律形成: **NOT_VERIFIED**。
- すべて derived architecture であり Original ARC の主張ではない。

## 実行ファイル

| スクリプト | 内容 |
|---|---|
| `arc_step_lm_bytes_hp_v1.py` | schedule / warmup / weight decay / activation / init / clip を可変にした step-LM |
| `run_hp_sweep_v1.py` | HP 12 config の一括比較 (w512, 2000 step, batch16, seq64) |
| `nnt_lite_bytes_v1.py` | NNT-lite: N セル + 低ランク通信 `M_ji = a_ji I + U_ji V_ji` + 共有 W |
| `run_nnt_sweep_v1.py` | topology (full/local/hub/self) + rank 比較 (N=4, d=128, inner=4, 3000 step) |
| `run_param_scaling_v1.py` | inner 深さ / feedback / width / NNT 状態分解 (D=512 固定) |
| `arc_step_lm_bytes_arch_v1.py` | 低ランク遷移 `W=A B` / `W=aI+AB`、RMSNorm、residual、tie 対応 |
| `run_arch_sweep_v1.py` | アーキテクチャ変種 + LR sweep + batch/seq sweep |

## Track A: HP sweep 結果 (w512, 2000 step, batch16, seq64, seed0)

| config | val_bpc | test_bpc | 備考 |
|---|---|---|---|
| baseline (cosine, gelu, init1.0, Adam) | **2.6463** | **2.5415** | 最良 |
| adamw_wd0.001 | 2.6464 | 2.5416 | 同等 |
| adamw_wd0.01 | 2.6471 | 2.5426 | 同等 |
| linear | 2.6482 | 2.5433 | ほぼ同等 |
| swish | 2.6484 | 2.5432 | ほぼ同等 |
| warmup10pct | 2.6690 | 2.5573 | 悪化 +0.023 |
| invsqrt | 2.6853 | 2.5824 | 悪化 +0.039 |
| onecycle | 2.6931 | 2.5819 | 悪化 +0.047 |
| init1.5 | 2.6977 | 2.5911 | 悪化 +0.051 |
| init0.5 | 2.7573 | 2.6682 | 悪化 +0.111 |
| relu2 | NaN | NaN | 発散 |
| noclip | 2.7378 | 2.6369 | 悪化 +0.0915（勾配クリップが重要） |

所見: この予算では baseline cosine + GELU + 直交 init1.0 が最も安定。warmup/onecycle/invsqrt は
短予算では不利。weight decay はほぼ無影響。init scale は 1.0 が最適。relu2 は正規化なしで発散。
**勾配クリップなし (noclip) は +0.0915 悪化** → clip は効いている。clip 値のスイープを追加
(`run_clip_sweep_v1.py`, w256, clip ∈ {0.25, 0.5, 1.0, 2.0, 5.0, none})。

## Track B: NNT topology sweep (N=4, d=128, inner=4, 3000 step)

| config | val_bpc | test_bpc | params | wall |
|---|---|---|---|---|
| full_r1 | 2.9921 | 2.9086 | 282,896 | 2096s |
| local_r1 | 2.9999 | 2.9177 | 282,896 | 2660s |
| hub_r1 | (terminated at 2500/3000) | | 282,896 | — |
| self_r1 / full_r4 | (not run: sweep stopped) | | | |

所見: full_r1 は step-LM w256 inner2 (2.9816, 196,864 params) より悪い。ただし wall は
GPU 3 ジョブ並列下の値なので速度比較には使わない。topology 差 (local -0.0078 vs full) は
わずかで、NNT cell 実装は 512 全状態に対して共有 nonlinear block が d=128 幅しかなく
容量不足の可能性。ハブ実行中に sweep を停止し、ターゲット予算の frontier sweep に GPU を
再配分した (部分結果は保存済み)。

## Track C: parameter-based scaling (2000 step, batch16, seq64)

| config | val_bpc | test_bpc | params |
|---|---|---|---|
| inner1_w256 | 2.9979 | 2.9111 | 196,864 |
| inner2_w256 | 2.9816 | 2.8868 | 196,864 |
| inner4_w256 | 2.9851 | 2.9049 | 196,864 |
| inner8_w256 | NaN | NaN | 196,864 |
| fb0.0_w256 | 2.9786 | — | 196,864 |
| fb0.5 / fb1.0 / fb2.0 | (running) | | |
| width 128/256/512 | (running) | | |
| NNT D=512: (1,512)/(2,256)/(4,128)/(8,64) | (running) | | |

所見: inner 1→2 は val -0.0163 の改善だが計算量は 2 倍。inner4 は inner2 よりわずかに悪く、
inner8 は正規化なしで発散 (NaN)。**feedback=0.0 (2.9786) は feedback=1.0 (2.9816) と同等か
わずかに良い** — 2000 step では scalar bit feedback の寄与はほぼない。残り feedback 値で確認中。

## Track D: architecture / LR / batch / seq sweep (2000 step)

| config | val_bpc | test_bpc | params | 備考 |
|---|---|---|---|---|
| **w512_rmsnorm** | **2.6241** | **2.5202** | 525,056 | baseline 2.6463 から **-0.0222 改善（新最良）** |
| **w320_rms (target内)** | **2.8186** | **2.7350** | 266,816 | ターゲット両内 (MAC 286,720); w320_dense 2.8713 から -0.0527 |
| w320_dense (target内) | 2.8713 | 2.7821 | 266,496 | 同予算の dense 対照 |
| w272_rms (target内) | 2.8848 | 2.8056 | 213,776 | MAC 217,600; w272_dense 2.9451 から -0.0603 |
| w272_dense (target内) | 2.9451 | 2.8616 | 213,504 | 同予算の dense 対照 |
| w512_residual | 1.96e27 (発散) | 1.97e27 | 524,544 | 正規化なし residual は発散 |
| w512_tie | 3.0979 | 3.0437 | 393,472 | embedding/head tying は -0.45 悪化 |
| w512_lowrank_r256 | 2.6848 | 2.5829 | 524,544 | `W=AB` 低ランク (r=w/2)、同 params で +0.0385 悪化 |
| w512_lowrank_r128 | 2.8812 | 2.8045 | 393,472 | r=w/4 で +0.235 悪化、param 25%減では割に合わず |
| w512_lowrank_r64/r32 | (running) | | | `W=AB` 低ランク遷移 (param/MAC削減) |
| w512_idlowrank_r128/r64 | (running) | | | `W=aI+AB` (NNT通信形式) |
| w256 lr 1e-4..2e-3 | (running) | | | LR スケール則 |
| w256 seq32/seq128, batch8/32 | (running) | | | 系列長・バッチ |

**リード: RMSNorm が効く。** w512_rmsnorm (norm を活性化前 z に適用、gamma 学習) が
2.6241/2.5202 で baseline 2.6463/2.5415 を -0.0222/-0.0213 上回った。

## Track E: clip sweep (follow-up)

w256 inner2 の baseline (clip1.0) = 2.9816。clip0.25 = 2.9817、clip0.5 = 2.9816、
clip2.0 = **2.9784** (最良)、clip5.0 = 2.9841。noclip のみ実行中。clip≈2.0 が最良だが差は小さい
(-0.0032)。clip なしだけが +0.09 悪化 → クリップは必要だが閾値は 0.25〜5 で鈍感。

## Track F: norm sweep (RMSNorm リードの追試, w256, 2000 step)

`run_norm_sweep_v1.py` (PID 24204) 実行中。`arc_step_lm_bytes_arch_v1.py` に
`norm_place ∈ {z, pre, state, pre_z, z_state}` / `norm ∈ {rms, layer}` / `norm_affine` を追加。
14 config: placement 5種, layernorm, no-affine, RMSNorm+relu2/swish（relu2 は norm なしで発散）,
RMSNorm+lowrank r128/r64, RMSNorm+tie, RMSNorm+residual, RMSNorm+lr1e-3, RMSNorm+inner4。

結果 (途中):
| config | val_bpc | 備考 |
|---|---|---|
| rms_z | **2.9218** | w256 baseline 2.9816 から -0.0598 |
| rms_pre | 2.9326 | z 適用より +0.0108 悪い |
| 他 12 config | (running) | |

## 文献リード (NNT / NGC)

- NNT (Hamdi & Sasano, 2026, alphaXiv 2612.nnt):
  - 64 cells (8x8 grid), 各セルが Transformer block を適用、全セル共有 block でパラメータ削減。
  - 通信チャネルは静的学習・線形、「scaled copy + rank-one correction maps」で
    同一または隣接レイヤー接続に限定。attention/softmax なし。
  - 入力は bottom layer に注入、top-layer 状態を平均して readout。
  - LM では cross-layer skip connections がある場合のみ 12-layer Transformer を上回る。
  - 通信除去 ablation: sorting -5.6pt, addition -9.0pt, reversal 差なし, parity -45.3pt。
  - 訓練スループットは 5-13x 低い。
- NGC (Pei & Wang, 2025/2026):
  - 重みを独立パラメータとして扱わず、低ランク分解 `W = A B^T` の「ニューロン状態」を学習。
  - パラメータベース / 通信ベースの効率化と整合。→ Track D の低ランク遷移 `W=AB` に対応。

## 次の判断ポイント

1. Track D の低ランク遷移で params/MAC を下げても bpc 劣化が小さい rank を特定
   → 有望 rank を w1024/w2048 の長い run へ昇格。
2. Track C の inner 深さ・feedback・NNT 状態分解の結果から、再帰/通信の費用対効果を判断。
3. Track A で baseline が最良なら、次は LR 大きさ (Track D) と正規化 (rmsnorm) を確認。
4. NNT は論文仕様 (bottom 注入 / top 平均 readout / 隣接+gird 接続) に寄せた改良版を検討。

## 遠い目標への推論 (低コスト・シミュレーション)

### 仮説 G: 状態容量とパラメータ容量の分離 (decoupled wide-state low-rank)
NNT の核心「パラメータ容量と状態容量は別物」を step-LM に直接適用する。
状態次元 D を大きくし、遷移を低ランク `W = A B` (A: D×r, B: r×D) にする。
- パラメータ ≈ 2Dr + 2De (低ランク埋め込み/ヘッド)
- MAC/token ≈ inner·2Dr + 2De
- **D (記憶容量) と r (パラメータ・計算) を独立に動かせる**

シミュレーション (手計算):
| 構成 | params | MAC/token | 状態次元 |
|---|---|---|---|
| dense w512 (baseline) | 524,544 | 655k | 512 |
| dec D2048 r64 e64 | 557,312 | 803k | **2048 (4x)** |
| dec D4096 r32 e32 | 540,928 | 803k | **4096 (8x)** |
| dec D4096 r32 e64 | 819,456 | 1.065M | 4096 |

→ baseline とほぼ同じ params/MAC で状態容量を 4〜8 倍にできる。
`decoupled_step_lm_v1.py` + `run_decoupled_sweep_v1.py` を実装・起動 (PID 32024)。
14 config: D 512/1024/2048/4096, r 32/64/128, e 32/64/128, RMSNorm 有無, identity_lowrank。

### 仮説 H: パラメータ空間の最適化 (Muon / 直交投影)
- **Muon**: 直交化した momentum で W を更新 (Newton-Schulz 5反復)、embed/head は Adam。
  大行列の更新方向をスペクトル的に揃える → パラメータベース最適化の有力候補。
- **周期直交投影**: W を SVD 極分解で最近傍直交行列に射影 (10/25/50 step ごと)。
  直交初期化が効く (init1.0 最良, initズレで悪化) ことから、学習中も直交性を保つと
  再帰の安定性が上がる可能性。
`opt_experiments_v1.py` + `run_opt_sweep_v1.py` を実装・起動 (PID 28472)。12 config
(Adam control, orth_e10/25/50, Muon lr 0.002..0.05, momentum 0.9, RMSNorm 併用)。
結果: orth_e10 2.9473 / orth_e25 2.9618 vs Adam control 2.6463 → **直交投影は大幅悪化**。
スペクトル解析の解釈と一致 (学習された特異値プロファイルを壊す)。Muon 結果待ち。

### その他の未着手の遠い方向 (メモ)
- **多時間スケール**: slow/fast 状態を分け、slow は低頻度更新 (NNT 拡張)。
- **状態依存/動的ルーティング**: 入力依存に通信・反復を変える (NNT Dynamic 拡張)。
- **stateful 学習**: バッチ間で状態を保持 (Transformer-XL 的)。
- **NNT 忠実版**: bottom 注入 / top 平均 readout / 8x8 grid 近傍+クロスレイヤー接続。
- **Deep supervision**: 中間 inner step にも next-byte loss を付ける。

## 学習済み W のスペクトル解析 (低コストシミュレーション, `spectral_analysis_v1.json`)

40k cosine checkpoint の W を SVD 解析:
| ckpt | sv_max | sv_min | stable rank | frac(sv>1) | frac(sv>2) | ‖WᵀW−I‖/row |
|---|---|---|---|---|---|---|
| w512 | 4.57 | 0.005 | 55.1 | 0.60 | 0.20 | 0.117 |
| w1024 | 8.63 | 0.0003 | 48.1 | 0.65 | 0.32 | 0.158 |
| w2048 | 23.36 | 0.0004 | 26.9 | 0.72 | 0.46 | 0.362 |

**重要な発見**:
- 学習後の W は直交から大きく外れ、**低有効ランク + 高ゲイン** (sv_max が幅とともに 4.6→23.4)。
- stable rank は 55→48→27 と幅とともに低下 → **広い W のパラメータの大部分はほぼ使われていない**。
  パラメータベースの低ランク化は理論的に整合的。ただし w512 lowrank r256 (+0.0385) は
  2000 step の学習不足/optimization の問題もあり得る。
- 高ゲインは activations を増幅するため RMSNorm が効く説明と整合。
- 直交投影 (orth_e10) が大きく悪化したのは、学習が獲得した**特異値プロファイル (増幅＋減衰構造)**
  を壊すためと解釈できる。単純な直交性維持ではなく、学習されたスペクトルを許す必要がある。
- 追加シミュレーション `ckpt_spectral_truncation_v1.py` 結果 (w1024 40k ckpt,
  baseline val 2.0513 / test 1.8726):
  | operation | val_bpc | delta |
  |---|---|---|
  | baseline | 2.0513 | 0 |
  | SVD truncate rank 512 | 2.3232 | +0.272 |
  | rank 384 | 2.7859 | +0.735 |
  | rank 256 | 3.6916 | +1.640 |
  | rank 128 | 5.1539 | +3.103 |
  | rank 64 | 7.4418 | +5.391 |
  | 推論時のみ RMSNorm | 7.4696 | +5.418 |
  | W をスペクトルノルム1に正規化 | 8.0155 | +7.964 |

  **解釈**: stable rank は小さいが、小さい特異値方向も動的に重要。事後的な SVD 切断・
  スケール変更・推論時 norm は壊滅的。→ 低ランク化・正規化は**学習時から**組み込む必要がある
  (低コスト事後圧縮は不可)。高ゲインを許した上で正規化を学習時に入れる RMSNorm の優位と整合。
  lowrank 学習 (r=w/2 で +0.039) が SVD 切断 (+0.272) よりはるかにマシなのは、学習が
  低ランク制約下でダイナミクスを再編成するため。

## Wave 2: ターゲット予算フロンティア (target params≤298,368 / MAC≤294,912)

先行結果から (a) RMSNorm、(b) low-rank / bottleneck 遷移、(c) 広い状態 D と小さい bottleneck e
を統合する。`arc_step_lm_bytes_arch_v1.py` を拡張:
- `lowrank` を効率実装 `(h Bᵀ) Aᵀ` に変更 (W を materialize しない、実計算も O(Dr))。
- **`bottleneck`** 追加: `z = act(h Bᵀ) Aᵀ` — 低ランク隠れ層 r に非線形性を入れた
  パラメータベースブロック (MLP 型)。線形 lowrank と同パラメータで比較可能。

新規起動 (低価値トラック NNT sweep, decoupled_sweep の後半は停止して GPU を再配分):
- **Track I** `run_arch_frontier_v1.py` (PID 3344): 16 config
  - w272/w320 dense 対照 vs RMSNorm (両ターゲット内)
  - w272/w320 lowrank r128 RMSNorm (ターゲット内)
  - w320 bottleneck r128 RMSNorm
  - w256 bottleneck r128 (no norm / rms), r64 rms, r64 rms inner4
  - w384 lowrank r64 rms (inner2 / inner4), r96 rms (ターゲット内)
  - w384 bottleneck r96 rms, r64 rms inner4 (線形 vs 非線形比較)
- **Track J** `run_decoupled_frontier_v1.py` (PID 1928): 15 config
  - D512 r128/r96/r64 × e16/e32/e64 × rms、identity_lowrank、bottleneck 比較
  - D768 r64 e16/e32 rms、bottleneck
  - D1024 r32/r48/r64 e16/e32 rms (広い状態容量のターゲット内テスト)
  すべて params≤298k / MAC≤295k の範囲を主対象に設計。

## 更新した次の判断ポイント
1. 学習済み W の SVD 切断で品質が保たれる rank を確認 → 低ランク r の設計指針に。
2. Track I/J でターゲット予算内の最良構成を特定 → w1024/w2048 の長い run へ昇格。
   特に RMSNorm + lowrank/bottleneck + inner4 (パラメータ再利用) の費用対効果。
3. feedback=0 が同等 → feedback の必要性を再検証 (feedback sweep の残り)。
4. RMSNorm + Muon の相性 (opt sweep) を確認。orth 投影は悪化なので停止も検討。

## Wave 3: Kronecker / tensor-train 分解による「フルランク高効率遷移」

SVD 切断が壊滅的 (rank512 で +0.272) → 低ランク W=AB は状態の表現力を制限しすぎる。
そこで**フルランクを保つ構造化行列**を導入する:
- 状態を P×Q 行列 H (D=P·Q) と見なし、遷移を **k 個の Kronecker 積の和**で表す:
  `z = Σ_m A_m H B_m^T`
- パラメータ: 遷移あたり k(P²+Q²) (dense の D² と比べ 50〜100 倍削減)
- MAC/inner: k·D·(P+Q) (dense の D² と比べ D/(P+Q) 倍削減、例 D512=16×32 で ~10x)
- k>1 で非分離な tensor-train operator になり、フルランク (rank≤k·min(P,Q)... ) を維持可能。
- k=1 は完全可分 (A⊗B) だが必要十分な混合か検証。k=2..8 で表現力を増やす。
- 埋め込み/ヘッドは e ボトルネックで更に削減可能 (D=768/1024 をターゲット内に収める)。

手計算の予算例:
| config | D (P×Q) | k | 遷移 params | 全 params | MAC/token | 状態次元 |
|---|---|---|---|---|---|---|
| dense w512 baseline | 512 | — | 262,144 | 524,544 | 655k | 512 |
| kron D512 k1 RMS | 512 (16×32) | 1 | 1,280 | 263,680 | 180k | 512 |
| kron D512 k3 RMS | 512 (16×32) | 3 | 3,840 | ~266k | 278k | 512 |
| kron D384 k6 RMS | 384 (16×24) | 6 | 4,992 | ~202k | 283k | 384 |
| kron D320 k8 RMS | 320 (16×20) | 8 | 5,248 | ~170k | 266k | 320 |
| kron D768 k3 e16 RMS | 768 (24×32) | 3 | 4,800 | ~37k | 287k | 768 |
| kron D1024 k2 e16 RMS | 1024 (32×32) | 2 | 4,096 | ~45k | 299k | 1024 |

実装 `kron_step_lm_v1.py` + sweep `run_kron_sweep_v1.py` — **部分結果 (k1/k2 完了後に停止)**:
| config | val_bpc | test_bpc | params | MAC | 所見 |
|---|---|---|---|---|---|
| D512_k1_rms | 3.2714 | 3.2150 | 264,192 | 180,224 | dense w320_rms (2.8186, params同程度) より **+0.45 悪化** |
| D512_k2_rms | 3.2331 | 3.1857 | 265,472 | 229,376 | k=2 で -0.038 改善するが依然大きく劣る |

**教訓**: Kronecker 和 (低 TT ランク k=1,2) は記憶容量シミュレーションでは dense 同等でも、
LM 学習の表現力には不足。forward は explicit `W=Σ A⊗B` と一致をユニット検証済み。
Kronecker k>2 はコスト対効果が悪そうなので sweep を停止し、より表現力の高い
Butterfly/Monarch (D log D ステージ積) に GPU を集中。arch_frontier も w272/w320 の
dense/rms 対照を得て停止 (残りの lowrank/bottleneck はメモリシミュ結果から優先度低)。

### 追加確定: ターゲット予算内 dense + RMSNorm
`arch_frontier` でターゲット (params≤298,368 / MAC≤294,912) の両方を満たす:
- **w320_rms**: params 266,816 / MAC 286,720, val 2.8186 / test 2.7350。
- **w272_rms**: params 213,776 / MAC 217,600, val 2.8848 / test 2.8056。
RMSNorm の改善幅は幅が狭いほど大きい (-0.0527 at w320, -0.0603 at w272, -0.0222 at w512) が、
w320 でも w512 には +0.194 劣る → 次は「ターゲット内で w512 並みの状態容量を確保する構造化遷移」。

## Wave 5: RMSNorm 追試 (優先度の高い 12 config)

`run_rms_followup_v1.py` を起動: w256 RMSNorm で inner4/inner8 (パラメータ再利用深さ)、
relu2/swish、no-affine、residual、lr1e-3、feedback=0、および w320/w512 の inner4/lr1e-3。
(その後、下記 Wave 6 を優先するため開始直後に停止・未完了。)

## Wave 6: 予算の再解釈 — inner=1 + 密状態 + ボトルネック I/O (重要)

これまでのターゲット内探索は「inner=2 を固定」して遷移を構造化する方向に偏っていた。
しかし MAC 予算の観点では:
- **inner=1 なら dense 遷移の MAC は D²** (inner2 の半分) → D=448〜512 が MAC≤294,912 に入る。
- **埋め込み/ヘッドを e 次元ボトルネック**にすれば params も ≤298,368 に入る。
  - D512 e16: params 287,488 / MAC 282,624 (両ターゲット内)
  - D448 e64: params 291,520 / MAC 274,432 (両ターゲット内)
  - D480 e40: params 290,056 / MAC 290,056 (両ターゲット内)
  - D512 e20: params 293,652 / MAC 293,652 (両ターゲット内)
  - D368 e16 inner2: params ~155k / MAC ~291k (両ターゲット内、inner2 比較)
- inner=1 は feedback が実質効かない (bit は初回 0) が、Track C で feedback=0 ≈ feedback=1
  (w256 2.9786 vs 2.9816) なのでコストは小さいと予想。
- inner1 vs inner2 の差は w256 で +0.0163 (2.9979 vs 2.9816) と小さい → w512 inner1 RMS は
  ~2.64-2.68 台が期待でき、ターゲット内最良 w320_rms 2.8186 を大きく超える可能性。
- リスク: e ボトルネックの表現損失。decoupled の lowrank 比較では e64 が full IO 比 +0.054
  (2.9348 vs 2.8812)。e16 はさらに損失があり得るため、e と D のトレードオフを掃引する。

`run_dense_io_sweep_v1.py` (11 config, 起動済み): D448/D416/D384 e64 inner1, D512 e16/e20/e32/e64
inner1, D480 e40, D512 e16 no-norm, D368 e16 inner2, D512 e16 inner2。
rms_followup は停止して GPU をこの高優先トラックに再配分。

### 最大 e のパレートフロンティア (代数的に厳密)
DecoupledStepLM の会計では (emb_tok lookup は 0 MAC, bias/γ込み):
- `params(D,e) = D² + e(2D+512) + D + 256`
- `MAC(D,e)    = D² + e(2D+256)`
両制約下で各 D の最大 e:
| D | 320 | 336 | 352 | 368 | 384 | 400 | 416 | 432 | 448 | 464 | 480 | 496 | 512 | 528 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e_max | 169 | 156 | 142 | 130 | 117 | 104 | 92 | 80 | 68 | 57 | 45 | 34 | 23 | 11 |

D512 の実質最大は e23 (params 298,240 / MAC 291,584)。sweep v1 の e16/20 は
やや保守的で、中 D では e を大きく取り切れていなかったため、
`run_dense_io_frontier_v2.py` に上記パレート点 (D400 e104, D432 e80, D384 e117,
D448 e68, D416 e92, D368 e130, D352 e142, D336 e156, D464 e57, D496 e34,
D512 e23 + D400 e104 no-norm) を用意した。

### 低コストシミュレーション: I/O 低ランク切断の影響 (post-hoc)
`io_rank_sensitivity_v1.py` / `results/io_rank_sensitivity_v1.json`:
w512 40k 学習済み ckpt (baseline val 2.1803, 16 batches) の埋め込み E または
ヘッド H を SVD rank k で post-hoc 切断した val bpc:
| k | 16 | 32 | 64 | 128 | 192 | 256(full) |
|---|---|---|---|---|---|---|
| head rank k | 4.544 | 3.967 | 3.125 | 2.438 | 2.196 | 2.180 |
| emb rank k | 6.362 | 5.370 | 4.321 | 2.900 | 2.330 | 2.180 |

post-hoc 切断は学習済みフルランク表現を壊すため大きく劣化する (訓練済み lowrank I/O の
e64 ペナルティが +0.05 程度だったのとは異なる; 学習時からの適応が必要)。
ただし I/O ボトルネック e が小さいと能力不足リスクが高いことを示す → max-e フロンティアを優先。

### Butterfly/Monarch トラックの中断
`run_struct_sweep_v1.py` の初回 config (D512_bfly_rms_in2) は 50 分経過しても
未完了 (unoptimized butterfly はステージごとの小カーネル乱発で非常に遅い; 速度目標
≥3x にも不利)。Kronecker が k1/k2 で 3.27/3.23 と振るわなかったことも踏まえ、
dense inner1 + bottleneck I/O フロンティアを優先して停止 (結果なしを記録)。

### v1 結果: dense inner1 + bottleneck I/O (一部で停止)
| config | val_bpc | test_bpc | params | MAC | 所見 |
|---|---|---|---|---|---|
| D448_e64_rms_in1 | 2.8462 | 2.7631 | 291,520 | 274,432 | w320_rms 2.8186 に +0.0276 及ばず |
| D512_e16_rms_in1 | 3.1192 | 3.0483 | 287,488 | 282,624 | e16 は壊滅的 (ボトルネック容量不足) |
| **D400_e104_rms_in1** (v2) | **2.8283** | **2.7426** | 297,104 | 269,824 | w320_rms に +0.0097 及ばず、テスト +0.0076 |

- **e の大きさが決定的**: e16 3.1192 → e64 2.8462 → e104 2.8283 (D は 512→448→400 と
  むしろ縮小しているのに改善)。ボトルネック解消が支配的で、D の拡大の利得は小さい。
- 学習ログも同傾向: step500 train CE D448_e64 2.2363 / D400_e104 2.2045 / D512_e16 2.4764。
- **結論 (重要)**: dense inner1 + I/O ボトルネックは、予算内で full-IO dense w320 inner2 RMS
  (2.8186) を超えられない。inner1 で D を広げても、e を上げるためのボトルネック損失と
  inner2 のパラメータ再利用 (2 回適用) の利得に負ける。v1 は D512_e16 完了後に停止
  (残りは v2 max-e フロンティアに吸収)。D400 e104 が現時点のボトルネック最良。
- 未検証のターゲット内 full-IO dense 最大幅: **D344 inner1** (params 295,064 / MAC 206,400)
  と **D325 inner2** (params 272,606 / MAC 294,450, w320 より僅かに広い)。後者は w320 を
  わずかに改善する可能性。D344 inner1 はボトルネックなしの inner1 対照。
- v2 追加結果: **D432_e80_rms_in1** val 2.8252 / test 2.7440 (params 297,392 / MAC 276,224)。
  D400_e104 (2.8283/2.7426) より val -0.0030 (test +0.0013)。max-e フロンティアは
  D400-432 付近で ~2.825 に飽和し、w320_rms (2.8186/2.7350) を僅差で超えられない。
  D384_e117 以降は不要と判断し v2 を停止 (D400, D432 の 2 点と v1 の D448, D512 で
  D-e トレードオフの傾向は把握済み)。

### Wave 8: dense variants (one-side full I/O, nonlinear bottleneck, max-width controls)
`run_dense_variants_v1.py` を起動:
- D325 inner2 full IO RMS (ターゲット内最大幅 inner2)
- D344 inner1 full IO RMS (ターゲット内最大幅 inner1, ボトルネックなし対照)
- one-side full I/O: D368 e109 input_full / head_full, D352 e137 input_full / head_full
  (どちらか一方をフル IO にしてパラメータをボトルネック側に集中; e が 109/137 と大きい)
- D400 both e104 に head_nonlin / input_nonlin / both_nonlin (GELU をボトルネック内に挿入,
  パラメータ・MAC ほぼ同じで表現力増)
- D400 e104 head_init_match (head_out 重み ×√3 で初期ロジット分散を full head に一致)
- D432 e80 head_nonlin, D400 e104 head_nonlin+initmatch
**注意**: これらの dense I/O バリアントはすべて derived architecture (dense 遷移は
Original ARC の「学習可能 W 1枚」に近いが、ボトルネック I/O は Original ARC 仕様外)。

## Wave 7: Shifted-block (block-diagonal + fixed cyclic permutation) 全ランク遷移

dense W の低パラメータ化の失敗 (lowrank は部分空間崩壊, Kronecker は表現力不足) と
butterfly の速度問題を踏まえた新構造:
- 状態 D を g ブロック×b 次元 (D=g·b) に reshape し、各ブロックに密 b×b 行列 W_i を適用、
  その後フラット座標を固定シフト (roll) してブロック境界を跨がせる。
- 演算子 `T = Roll_s · blockdiag(W_1..W_g)` は **フルランク** (W_i 直交初期化、
  Roll は置換) で、低ランクのような部分空間崩壊がない。パラメータ D·b、MAC/step D·b。
- D=512, b64: transition params/MAC 32,768、full I/O + RMS で
  params 295,680 / MAC(inner4) 264,192 — **両ターゲット内**。inner4 のパラメータ再利用。
  D512 b32 inner9: params 279,296 / MAC 283,136。D448 b64 inner6: params258,752/MAC289,408。
  D512 b128 e127 inner2: params261,376/MAC294,656。D384 b64 inner7: params221,824/MAC273,024。
- ブロック内は密行列 (b64) なので 2×2 butterfly より局所混合が強く、実装は
  einsum 1回 + roll で dense に近い速度 (GPU カーネル数が少ない)。
- `shifted_block_step_lm_v1.py` + `run_shifted_block_sweep_v1.py` (10 config) を起動。
  shift=1 と shift=33 (半分ブロックずらしで跨ブロック混合を速く) を比較。
- 追補: `run_dense_io_frontier_v2.py` の max-e パレート点 12 config も並行起動。
- **途中経過 (停止)**: D512 b64 inner4 shift1 rms は step500 train CE 2.2292, step1000
  2.1623, step1500 2.1098 (compare dense D325 inner2 full: step500 2.1707, step1000
  2.0499, step1500 1.9775)。収束が明確に遅く、2000 step 完了まで約35分と高コスト。
  GPU を dense variants に優先するため step1500 で停止 (final val なし)。
  仮説: cyclic shift=1 はブロック間混合が遅すぎる (境界を跨ぐのは 1 座標/step)、
  また transition パラメータ 32k で lr=5e-4 は不足の可能性。将来 shift=33/ランダム置換と
  lr sweep を少 token スクリーニング (batch 大) で再検証する。**現時点では負の結果。**

### ターゲット内 dense 新ベースライン
- **D325_in2_full_rms** (full IO, inner2, RMS): val **2.8176** / test **2.7311**,
  params 272,606, MAC 294,450 — 両ターゲット内。w320_rms (2.8186/2.7350) を
  わずかに更新 (val -0.0010, test -0.0039)。理論最大幅 D325 (MAC 制約) の効果は小さい。
- **D344_in1_full_rms**: val **2.9102** / test **2.8352** (params 295,064, MAC 206,400)。
  inner2 D325 (2.8176) から **+0.0926 悪化**。同一予算内では「幅を削ってでも inner2 の
  深さ(パラメータ再利用)を取る」方が圧倒的に有利。inner1 は幅 344 では MAC を大きく
  余らせてもパラメータ上限で D を増やせない (D344 が full-IO params 上限)。
- 対照的に bottleneck I/O なら D400-432 inner1 で 2.825-2.828 と inner1 でも大幅改善
  → 幅 D の効果は大きく、full-IO の幅上限 D344 が損。**one-side full I/O
  (input_full + bottleneck head) は内訳: emb 256D は lookup で MAC 0、head bottleneck
  は MAC e(D+256) と軽いため、幅を稼ぐのに有利**。inner2 D340 e106 で両予算内
  (params 266k/MAC 294,376) の計算を確認。head_full (bottleneck input + full head) は
  MAC 256D が重く inner2 では D320 e25 程度が限界。

## Wave 9 結果 (CUDA graph trainer, 2000 step, seed0, すべて両ターゲット内)
| config | val_bpc | test_bpc | params | MAC | 備考 |
|---|---|---|---|---|---|
| **pair_inner3_D273** (K3 M2 D273 full IO) | **2.7366** | **2.6385** | 289,636 | 293,475 | **大幅新ベスト** (-0.0810/-0.0926 vs D325) |
| D340_in2_inputfull_e106 (one-side) | 2.7940 | 2.6938 | 266,412 | 294,376 | inner2 full-emb+bottleneck-head 最良 |
| D340_in2_inputfull_e106_headnonlin | 2.7967 | 2.7031 | 266,412 | 294,376 | nonlinearity は僅かに悪化 |
| D300_e134_in2_both_rms | 2.8016 | 2.7074 | 239,564 | 294,704 | both bottleneck inner2 |
| D288_e155_in2_both_rms | 2.7941 | 2.7191 | 252,128 | 294,848 | val は D340 one-side 並み |
| **triple_inner4_D240** (K4 M3 D240 full IO) | **2.7296** | **2.6374** | 296,416 | 291,840 | 更に更新 (pair_inner3 を val -0.0070) |
| oneside D344_in2_inputfull_e97 | 2.7803 | 2.6862 | 265,200 | 294,872 | one-side 最良 (幅優先が有利) |
| both D272_e183_in2_rms | 2.8122 | 2.7278 | 267,760 | 294,368 | both bottleneck は幅狭く不利 |
| D325_in2_full_rms (旧ベスト) | 2.8176 | 2.7311 | 272,606 | 294,450 | 参照 |

**解釈**: D273 は D325 より 52 も狭いのに、inner3 (W0,W1,W0 の独立2行列サイクル) が
深さ + 行列多様性で **-0.081 bpc** 改善。パラメータを W の多様性に使う設計が効く。
memory capacity 要件 (フルランク) も各 W_i が直交初期化・フルランクで満たす。
残りの sweep (triple_inner4_D240, pair_inner4_D240, triple_inner5_D218, pair_inner2_D278,
tied 対照, both bottleneck 残り, one-side 残り) を CUDA graph で高速収集中。
追加で `run_mm_diagonal_v1.py` を準備: K5 M4 D216, K6 M5 D196, K7 M6 D180,
K8 M6 D176, K9 M7 D166, 非最大 K6 M4 D201 / K7 M5 D187 / K3 M3 D240。
- GPU 3 並列でもほぼ線形にスループット (各 config 1~2 分)。4 本目は不要。

## Wave 11: 多行列モデルの HP tuning + 深さ/幅ダイアゴナル
### `run_mm_tuning_v1.py` (K4 M3 D240 base, 2000 step, CUDA graph)
| config | val_bpc | test_bpc | 備考 |
|---|---|---|---|
| **lr1e-3** | **2.5962** | **2.4881** | base (2.7296) から **-0.1334**、新ベスト |
| lr7e-4 | 2.6558 | 2.5557 | LR増で単調改善 |
| clip2 | 2.7183 | 2.6240 | clip 2 は base より -0.0113 |
| swish | 2.7227 | 2.6199 | GELU より僅かに良い |
| feedback0 | 2.7259 | 2.6327 | feedback は僅かに効く |
| norm_layer | 2.7487 | 2.6462 | RMS > Layer |
| relu2 | 2.7938 | 2.6986 | RMSNorm 下でも GELU に劣る |
| norm_none | 2.8460 | 2.7522 | RMSNorm 必須 |
| lr3e-4 | 2.8632 | 2.7828 | LR 不足 |

### `run_mm_diagonal_v1.py` (lr5e-4, K/M/D diagonal)
| config | val_bpc | test_bpc | params | MAC |
|---|---|---|---|---|
| **K3_M3_D240** | **2.7244** | **2.6184** | 296,176 | 234,240 |
| K5_M4_D216 | 2.7298 | 2.6338 | 297,688 | 288,576 |
| K6_M5_D196 | 2.7542 | 2.6445 | 293,080 | 280,672 |
| K6_M4_D201 | 2.7692 | 2.6738 | 265,174 | 293,862 |
| K7_M6_D180 | 2.7748 | 2.6885 | 287,176 | 272,880 |
| K7_M5_D187 | 2.7879 | 2.6954 | 271,219 | 292,655 |
| K8_M6_D176 | 2.7955 | 2.7089 | 276,576 | 292,864 |
| K9_M7_D166 | 2.8127 | 2.7266 | 278,472 | 290,500 |

**解釈**: lr5e-4 では K3 M3 D240 (浅く・広く) が最良。深く細くするほど悪化 (2000 step では
最適化が追いつかない)。ただし LR 1e-3 で形の最適点が動く可能性が高いので
`run_mm_lr_v2.py` で K3/K4/K5/K3-M2/tied と lr1.5e-3/2e-3 を再探索中。
**注**: `params()` 式が gamma を二重計上しており +D 過大だった (実 numel と不一致)。
修正済み (`run_lr_transfer_v1.py` では assert で実 numel 一致を確認)。旧 JSON の params は
最大 +D 過大だが全 config 予算内の結論は不変。
**失敗**: `mm_sweep_v1` の triple_inner5_D218 が eval 付近で CUDA illegal memory access、
以降の同時実行 config (pair_inner2_D278, tied 対照, pair_inner4_none) は同一プロセス内で
連鎖失敗し JSON は val=None。3 並列 + グラフキャプチャの競合が原因の可能性。以降 2 並列以下。
## Wave 12: LR 1e-3〜 の転用と形状/正則化探索 (途中結果)
| config | val_bpc | test_bpc | params | MAC | 備考 |
|---|---|---|---|---|---|
| **mm K3_M3_D240 lr3e-3** | **2.5139** | **2.3924** | 296,176 | 234,240 | 現ベスト (lr 飽和域) |
| mm K3_M3_D240 lr4e-3 | 2.5145 | 2.3994 | 296,176 | 234,240 | lr3e-3 と同等以下 (最適は ~3e-3) |
| mm K3_M3_D240 lr6e-3 | 2.5332 | 2.4246 | 296,176 | 234,240 | 高すぎて悪化 (負の境界) |
| mm K3_M3_D240 lr2e-3 warmup100 | 2.5269 | 2.4166 | 296,176 | 234,240 | no-warmup 2.5296/2.4069 と同等以下 |
| mm K3_M3_D240 lr2e-3 min4e-4 | 2.5374 | 2.4169 | 296,176 | 234,240 | floor 4e-4 は悪化 |
| mm K3_M3_D240 lr3e-3 beta2=0.95 | 2.5220 | 2.4114 | 296,176 | 234,240 | default 0.999 より悪い |
| mm K3_M3_D240 lr3e-3 beta2=0.99 | 2.5146 | 2.3991 | 296,176 | 234,240 | default 0.999 より僅かに悪い |
| mm K3_M3_D240 lr3e-3 min1.5e-4 | 2.5123 | 2.3925 | 296,176 | 234,240 | default min3e-4 と同等 |
| mm K3_M3_D240 lr3e-3 min0 | 2.5190 | 2.4036 | 296,176 | 234,240 | min0 は悪化 (floor 必要) |
| mm K3_M3_D240 lr3e-3 beta1=0.95 | 2.5319 | 2.4220 | 296,176 | 234,240 | default 0.9 より悪い |

## Wave 13: 長 horizon 検証 (2000→5000 steps) と Transformer 同一予算比較
`run_mm_long_v1.py`: K3_M3_D240, full untied IO, RMSNorm, GELU, lr3e-3→3e-4 cosine,
batch16 seq64, seed0, 全ターゲット内 (params 296,176 = 0.0993x TF d384, MAC 234,240 = 0.0794x)。
| run | val_bpc | test_bpc | wall(s) | 備考 |
|---|---|---|---|---|
| mm K3_M3_D240 2k | 2.5139 | 2.3924 | ~120 | 5k の起点 |
| **mm K3_M3_D240 5k** | **2.3773** | **2.2592** | 216 | **TF d384 L2 ff1024 ctx64 5k (batch32, lr3e-4) 2.3798/2.2593 に勝る/同等** |
| **mm K3_M3_D240 10k** | **2.3063** | **2.1949** | 431 | 10.24M tokens; TF d384 5k batch32 lr3e-4 (10.24M) 2.3798/2.2593 に -0.0735/-0.0644。ただし TF を lr1e-3 に調整すると 2.2824/2.1554 で TF が上 |
| mm K3_M3_D240 20k | 2.2489 | 2.1267 | 917 | 20.48M tokens; 3並列下の wall |
| mm K3_M3_D240 40k | 2.2018 | 2.0870 | 668 | 40.96M tokens; 単独実行 |
| 3-seed 2k (seed0/1/2) | 2.5139/2.5041/2.5039 (mean 2.5073 ±0.0057) | 2.3924/2.3945/2.4097 (mean 2.3989 ±0.0094) | | 2000 step seed 安定 |

同一 batch16/seq64 の TF bytes d384 L2 ff1024 ctx64 (2,983,680 params, 2,949,120 MAC):
| run | lr | val_bpc | test_bpc |
|---|---|---|---|
| TF 2k b16 | 3e-4 | 2.7932 | 2.7091 |
| TF 2k b16 | 1e-3 | 2.6323 | 2.5353 |
| TF 5k b16 | 3e-4 | 2.4854 | 2.3827 |
| TF 5k b16 | 1e-3 | 2.3977 | 2.2901 |
| TF 2k b16 lr3e-3 | 3e-3 | 2.8356 | 2.7688 (lr 高すぎ) |
| TF 5k b32 lr1e-3 (10.24M tok) | 1e-3 | 2.2824 | 2.1554 (TF LR 調整時) |
| mm K3_M3_D240 2k b16 (lr3e-3) | 3e-3 | **2.5139** | **2.3924** |
| mm K3_M3_D240 5k b16 (lr3e-3) | 3e-3 | **2.3773** | **2.2592** |

注意制限: 派生アーキテクチャ (独立3行列サイクル + full untied IO) であり Original ARC ではない。
長 horizon は single seed。TF は learning-rate を {3e-4, 1e-3, 3e-3} のみ探索 (constant LR)。
推論速度≥3x は別途 GPU ベンチで **未達** (TF eager の 69.7x 遅い; CUDA graph でも 2.25x 遅い)。
累積再利用・自律形成は未検証。
| mm K3_M3_D258_e62 lr4e-3 | 2.5197 | 2.4135 | 298,122 | 231,560 | bottleneck は lr4 で更に悪化 |
| mm K3_M3_D240 lr3e-3 min6e-4 | 2.5264 | 2.4053 | 296,176 | 234,240 | floor 6e-4 は悪化 |
| mm K3_M3_D258_e62 lr3e-3 | 2.5163 | 2.4055 | 298,122 | 231,560 | bottleneck は lr2e-3 2.5169 から頭打ち |
| mm K3_M2_D273 lr2e-3 | 2.5241 | 2.4173 | 289,363 | 293,475 | M3 D240 lr2e-3 2.5296/2.4069 と val/test 逆転 |
| mm K4_M3_D240 lr3e-3 (control) | 2.5244 | 2.4103 | 296,176 | 291,840 | K3 2.5139/2.3924 より悪い (深さ3が最適) |
| mm K3_M2_D273 lr3e-3 (control) | 2.5052 | 2.3931 | 289,363 | 293,475 | M3 D240 とほぼ同等 (val -0.0087/test +0.0007) |
| mm swish lr3e-3 (control) | 2.5278 | 2.4168 | 296,176 | 234,240 | 高 LR では GELU が明確に勝つ |
| TF 5k b16 lr3e-3 | - | 2.5472 | 2.4580 | lr3e-3 は TF でも悪化 (TF 最良は lr1e-3) |
| mm K3_M3_D258_e62 lr2e-3 | 2.5169 | 2.4047 | 298,122 | 231,560 | bottleneck 最良 (full D240 lr2e-3 2.5296 に勝つ) |
| mm K4_M3_D240 lr2e-3 | 2.5305 | 2.4209 | 296,176 | 291,840 | K3 より僅かに悪い |
| mm K3_M3_D258_e62 lr2e-3 min4e-4 | 2.5292 | 2.4155 | 298,122 | 231,560 | floor 4e-4 は悪化 (2e-4 > 4e-4) |
| mm K3_M3_D240_e113 lr2e-3 | 2.5298 | 2.4222 | 290,784 | 228,848 | 同 D240 で bottleneck head は test +0.015 悪化 |
| mm K3_M3_D240 lr2.5e-3 | 2.5200 | 2.4070 | 296,176 | 234,240 | lr2e-3 から val -0.010 / test 同等 |
| mm K3_M3_D240 lr2e-3 | 2.5296 | 2.4069 | 296,176 | 234,240 | 前ベスト |
| mm K3_M2_D292_e71 lr1e-3 | 2.5832 | 2.4676 | 284,736 | 294,700 | bottleneck 2行列版 |
| mm K3_M3_D240 lr1.5e-3 | 2.5481 | 2.4398 | 296,176 | 234,240 | lr 増で更に改善 |
| **mm K3_M3_D258_e62 lr1e-3** | **2.5773** | **2.4558** | 298,122 | 231,560 | bottleneck head で D258 拡大が full D240 (2.5936) に勝つ |
| mm K4_M3_D256_e64 lr1e-3 | 2.5982 | 2.4827 | 295,424 | 294,912 | bottleneck head は full K4 2.5962 とほぼ同等 |
| **mm Tied_M1_K3_D273 lr1e-3** | 2.7318 | 2.6297 | 214,834 | 293,475 | 単一行列 tie 対照: 独立2行列 (2.5987) に -0.133 大敗 → 行列多様性が本質 |
| mm K4_M2_D241 lr1e-3 | 2.6594 | 2.5583 | 240,051 | 294,020 | 2行列 inner4 は劣る |
| mm K3_M3_D240 lr1e-3 min2e-4 | 2.5892 | 2.4697 | 296,176 | 234,240 | lr1e-3 最良 |
| mm K3_M3_D240 lr1e-3 | 2.5936 | 2.4738 | 296,176 | 234,240 | 基準 |
| mm K4_M3_D240 lr1e-3 | 2.5962 | 2.4881 | 296,176 | 291,840 | 深さ4は僅かに悪化 |
| mm K3_M3_D240 lr1e-3 clip2 | 2.5963 | 2.4721 | 296,176 | 234,240 | clip2 はほぼ中立 |
| mm K5_M4_D216 lr1e-3 | 2.6101 | 2.5001 | 297,688 | 288,576 | 深さ5は更に悪化 |
| one-side D336_in2_e116 lr1e-3 | 2.6423 | 2.5343 | 268,176 | 294,464 | lr5e-4 2.7781 から -0.136 |
| both D288_in2_e155 lr1e-3 | 2.6594 | 2.5754 | 252,128 | 294,848 | lr5e-4 2.7941 から -0.135 |
| D320_in1_full_rms lr1e-3 | 2.7828 | 2.6993 | 266,816 | 184,320 | lr5e-4 2.8186 から -0.036 のみ |
| mm K2_M2_D278 lr1e-3 | 2.6093 | 2.5039 | 297,438 | 225,736 | K2 は K3 より悪い |
| mm K3_M2_D273 lr1e-3 | 2.5987 | 2.4846 | 289,363 | 293,475 | M3 D240 に僅かに劣る |
| mm K2_M1_D325 lr1e-3 | 2.6678 | 2.5624 | 272,606 | 294,450 | lr5e-4 2.8176 から -0.150 |

**解釈**: LR 1e-3 の恩恵は深いモデル (inner 2-4) で極端に大きく (-0.13)、
単一遷移 inner1 では小さい (-0.036)。2000 step では深いモデルが LR 不足だった。
multi-matrix が依然最良 (2.5892 vs one-side 2.6423)。K3 が K4/K5 より良く、
浅く広い方が良い傾向 (ただし K2 は未確認)。min lr 2e-4 が 1e-4 より -0.0044。
後続: `run_mm_bottleneck_v1.py` は 4 config 完了後に残り hnl を停止 (JSON なし)。
`run_mm_bottleneck_v2.py` (bottleneck を lr2e-3 で展開)、`run_mm_lr_v3.py`
(lr2.5e-3/3e-3/4e-3, K4, K3_M2, min4e-4, warmup, clip2)、`run_mm_lr_v4.py`
(bottleneck D258_e62 + lr3e-3/4e-3/5e-3, floor, warmup, clip2) を実行中。

## Wave 9: 複数遷移行列サイクル (multi-matrix cycled dense inner) + one-side I/O (計画時点)
仮説: これまでの結果は (a) inner 深さが支配的、(b) full-IO では幅が params 上限で
D344 に固定されるが bottleneck/one-side で幅を稼げる、(c) inner2 D325 は同じ W を
2回使うため params 25k 余り。→ 余った予算を **独立した密 W_1..W_k のサイクル**
(W_0,W_1,...,W_{k-1},W_0,...) に配分し、同一 MAC で表現力・勾配経路を増やす。
- `multi_matrix_step_lm_v1.py` + `run_multi_matrix_sweep_v1.py` を起動。全 config
  full untied IO / RMS / GELU / feedback1.0、2000 step、すべて両ターゲット内:
  - tied_inner3_D273: params 215,107 / MAC 293,475 (1行列×3回, 深さ対照)
  - **pair_inner3_D273**: params 289,636 / MAC 293,475 (W1,W2,W1; 両予算をほぼ満たす)
  - **triple_inner4_D240**: params 296,416 / MAC 291,840 (W1,W2,W3,W1)
  - pair_inner4_D240: params 238,816 / MAC 291,840 (W1,W2,W1,W2)
  - pair_inner2_D278: params 297,716 / MAC 225,736 (W1,W2; MAC 余り)
  - triple_inner5_D218: params 254,880 / MAC 293,428 (3行列×5)
  - tied_inner4_D240: params 181,216 / MAC 291,840 (深さ4対照)
  - pair_inner4_D240_none: 同上 norm none (norm 対照)
- 並行して `run_dense_variants_v1.py` (one-side I/O, 非線形 bottleneck, head init) が進行中。
- 観察: GPU 利用率は 1 ジョブで ~48% だが 2 並列で ~98% になり各ジョブは約2倍遅くなる。
  スループットはほぼ2倍なので 2 並列維持。ただし 3 本目は入れない。
## Wave 10: CUDA Graph 高速学習ループ (探索スループット 19x)
eager の step-LM は小行列・系列ループのため Python/CUDA 起動オーバーヘッド支配
(D325 inner2 full で 317 ms/step、GPU 利用率 1ジョブ ~48%)。
`fast_graph_train_v1.py` で forward/backward/grad-clip/手書きAdam更新/stepカウンタを
1 つの CUDA Graph にキャプチャし、静的入力バッファへ batch を copy、LR は device
scalar を `fill_` してから replay する方式を実装。
- **検証**: D64 25 step で eager と重み最大差 1.0e-5、最終 loss 差 2.4e-6。
  D325 inner2 full rms 2000 step を再現: 学習ログ CE 2.1707 / 2.0499 / 1.9775 / 1.9002
  が eager と完全一致、val **2.8176** / test **2.7311** も完全一致。
- **速度**: 2000 step + eval が 568s → **30s** (19x)。以降の探索は全てこの
  `cuda_graph_v1` trainer を使用 (JSON に `trainer` field 記録)。
- これにより 1 config ~30-60s で回るため、Wave 9 の 3 sweep を同時再起動:
  `run_multi_matrix_sweep_v1.py`, `run_oneside_inner2_v1.py`,
  `run_both_inner2_v1.py`。事前に途中停止した eager 実行の観察 (step500):
  pair_inner3_D273 2.1049 vs tied_inner3_D273 2.2035 (独立性の効果が大きい示唆)、
  D340_in2_inputfull_e106 2.1594 (D325_in2_full 2.1707 と同等で step1000 では
  2.0714 vs D325 2.0499 とやや遅れ)。

### dense variants 停止前の結果
- `run_dense_variants_v1.py` は 4 config で停止 (one-side の inner1 比較だけで十分):
  - D325_in2_full_rms val 2.8176 / test 2.7311 (既報, 新ベースライン)
  - D344_in1_full_rms 2.9102 / 2.8352
  - **D368_in1_inputfull_e109_rms** val **2.8551** / test **2.7833**, params 298,272,
    MAC 203,440
  - D368_in1_headfull_e109_rms val 2.8887 / test 2.8180, params 298,272, MAC 269,744
  - **input_full (full emb + bottleneck head) が head_full を明確に上回る**
    (-0.0336 val)。full embedding lookup は MAC 0 で head bottleneck は軽いため、
    同じ D/e でも MAC が 25% 少ない。full head は MAC 256D が重く不利。残り
    (D352 inputfull/headfull, 非線形 bottleneck, head init) は停止し、one-side は
    inner2 に直接適用する (`run_oneside_inner2_v1.py`)。
- 停止時の未完 config は JSON なし (結果として記録しない)。
初期化: A_m,B_m は直交行列 × 1/sqrt(k) (出力スケールを dense 直交 init とほぼ揃える)。
RMSNorm を z に適用。低価値になった param_scaling sweep (fb0.5 以降/width/NNT分解) は
停止して GPU を Kron sweep に再配分 (fb0.0/1.0 の結果は保存済み)。

## Wave 4: Butterfly / Monarch 構造化フルランク遷移

Kronecker と同じ「フルランクだが低パラメータ・低 MAC」の別構造:
- **Butterfly**: log2(D) ステージの学習 2×2 混合 (stride 2^l)。
  パラメータ `2·D·log2D` (D512 で 9,216)、MAC/transition `2·D·log2D` (inner2 で 18,432)。
  一般 2×2 行列 (4 パラメータ/ペア) で初期化は回転行列 — 学習されたゲインを許す。
- **Monarch**: 2 層ブロック対角 (サイズ b, g=D/b) を reshape/transpose で挟む。
  パラメータ `D·(b+g)` (D512, b16,g32 で 24,576)、MAC 同様。
- D512 は emb/head 込みでも params ~272k (butterfly) / ~287k (monarch)、MAC ~150-180k で
  両ターゲット内。inner 4/8 のパラメータ再利用も MAC 内 (butterfly inner8 でも ~205k)。
- D768/1024 は e=16 ボトルネックでターゲット内。

実装 `structured_step_lm_v1.py` + `run_struct_sweep_v1.py` (PID 起動済み, 11 config)。

### GPU 優先度の再配分 (スループット改善)
複数 sweep 並列で 1 config が ~1000s かかっていたため、低価値・重複トラックを停止:
- 停止: norm_sweep (rms_z 2.9218, rms_pre 2.9326 の 2 config のみ保存), arch_sweep
  (lowrank r256 2.6848, r128 2.8812, rmsnorm 2.6241, residual 発散, tie 3.0979 保存),
  decoupled_frontier (開始直後), clip_sweep (noclip 実行中に停止; clip0.25-5 保存),
  opt_sweep (orth_e10/e25 保存), muon_sweep (開始直後).
- 継続: **Track I arch_frontier**, **Track K kron_sweep** + 新規 **Track L struct_sweep**。
  優先度の高い 3 本に GPU を集中する。停止分の再開は結果次第で後日コンパクトに実施。

### 低コストシミュレーション: 状態の線形メモリ容量
`memory_capacity_sim_v1.py` (初版, R² はプローブ過学習で負に発散; 参考値):
- dense の k=1 (直前トークン) 線形デコード精度 **50%** (dense_rms 45%)。
- lowrank_r128_none 1.5%、lowrank_r64_rms 3.4%、bottleneck_r64_rms 1.3% — ほぼ chance (1/256=0.39%)。
- lowrank は state_rms が崩壊 (0.02-0.07 vs dense 0.43) → RMSNorm で 0.63 に回復するが精度は低い。
  直交因子 A,B の低ランク W=AB は部分等長で、反復適用により線形に取り出せる記憶が速く消える。
`memory_capacity_sim_v2.py` 結果 (T=3000, KMAX=16, λ=5; 線形プローブ精度):
| config | state_rms | k=0 | k=1 (直前) | k=2 | 平均(k1..16) |
|---|---|---|---|---|---|
| dense_none | 0.436 | 1.000 | **0.899** | 0.010 | 0.0596 |
| dense_rms | 0.639 | 1.000 | 0.880 | 0.024 | 0.0597 |
| lowrank_r64_none | 0.034 | 1.000 | 0.008 | 0.003 | 0.0042 |
| lowrank_r128_none | 0.074 | 1.000 | 0.026 | 0.003 | 0.0053 |
| lowrank_r128_rms | 0.639 | 1.000 | 0.218 | 0.009 | 0.0169 |
| **kron_k1_none** | 0.448 | 1.000 | **0.907** | 0.011 | 0.0607 |
| **kron_k1_rms** | 0.649 | 1.000 | **0.894** | 0.023 | 0.0608 |
| **kron_k2_rms** | 0.634 | 1.000 | **0.740** | 0.006 | 0.0503 |
| **kron_k3_rms** | 0.645 | 1.000 | **0.707** | 0.010 | 0.0488 |
| bottleneck_r64_rms | 0.634 | 0.985 | 0.041 | 0.001 | 0.0055 |

**結論 (アーキテクチャ選択の強い根拠)**: フルランク直交 Kronecker k=1 は dense と
同等の状態記憶 (k=1 精度 0.907 vs 0.899)、k=2/3 も 0.74/0.71 と低ランク (0.01-0.22) を
圧倒。低ランク W=AB の記憶崩壊は因子直交でも起きる (部分等長の反復収縮)。
→ Kronecker 系列 (フルランク構造化遷移) を優先的に検証する価値が高い。

## Wave 15: EMA・長 horizon 追試・追加対照・融合推論カーネル (追記)

### EMA と optimizer (2000 step, lr3e-3, K3_M3_D240 unless noted)
| config | val_bpc | test_bpc | 備考 |
|---|---|---|---|
| base (EMAなし) | 2.5139 | 2.3924 | seed0 |
| **EMA 0.99** | **2.5032** | **2.3855** | seed0, -0.0107/-0.0069 |
| EMA 0.98 | 2.5038 | 2.3855 | 同等 |
| EMA 0.97 | 2.5050 | 2.3863 | やや弱い |
| EMA 0.995 | 2.5065 | 2.3896 | 弱い |
| EMA 0.99 3-seed mean (seed0/1/2) | **2.4988 ± 0.0042** | **2.3915 ± 0.0118** | seed1 2.4948/2.3840, seed2 2.4983/2.4051 (EMAなし 3seed 2.5073/2.3989 から -0.0085/-0.0074) |
| EMA 0.99 + wd0.01 | 2.5009 | 2.3838 | seed0 のみ、僅かに追加改善 |
| wd0.01 (EMAなし) | 2.5112 | 2.3904 | seed0 のみ |
| wd0.1 (EMAなし) | 2.5205 | 2.4098 | 強い wd は悪化 |
| **K3_M2_D273 + EMA 0.99** | **2.4968** | **2.3847** | seed0, 2k 最良 (EMAなし 2.5052/2.3931) |
| K4_M4_D216 (EMAなし) | 2.5366 | 2.4295 | 4 行列・深さ4 は劣る |
| feedback0 (EMAなし) | 2.5144 | 2.4050 | test +0.013 悪化 |
| tie_io_M3_D273 (EMAなし) | 3.0010 | 2.9313 | IO tying は大幅悪化 |
| emb_scale 0.5 / 0.75 / 1.5 (EMA0.99) | 2.5000 / 2.5009 / 2.5204 | 2.3921 / 2.3893 / 2.4190 | ~中立〜悪化 (default 1.0: 2.5032/2.3855) |
| continuous cycle M2_D273 (EMA0.99) | 2.6932 | 2.5991 | token 間で位相を進めると +0.196/+0.214 大幅悪化 (負の結果) |

### 長 horizon (seed0 unless noted; lr3e-3→3e-4, batch16 seq64)
- K3_M2_D273 (EMAなし): 5k 2.3751/2.2507、10k **2.2994/2.1862**。
- **K3_M2_D273 + EMA 0.99**:
  - 5k: seed0 **2.3653/2.2412**, seed1 2.3685/2.2633, seed2 2.3761/2.2610
    → 3-seed mean **2.3700 ± 0.0055 / 2.2552 ± 0.0121**
  - 10k: **2.2930/2.1795** (EMAなし 2.2994/2.1862 から -0.0064/-0.0067)
  - 40k: **2.2052/2.0875** (単独 wall 692s)。noEMA M3_D240 40k (2.2018/2.0870) とほぼ同等で、
    M3 の方が MAC 20% 少ない (234,240 vs 293,475)。40k では shape 差はほぼ消える。
- K3_M3_D240 + EMA 0.99: 5k seed0 2.3695/2.2510, seed1 2.3668/2.2554
  → 2-seed mean 2.3681 ±0.0019 / 2.2532 ±0.0031 (EMAなし 2.3773/2.2592 から -0.0092/-0.0060)。
- K3_M3_D240 (EMAなし) 5k の LR sweep: lr1.5e-3 2.3936/2.2759、lr2e-3 2.3840/2.2644、
  lr2.5e-3 2.3820/2.2685、lr3e-3 **2.3773/2.2592** → 5k でも lr3e-3 が最良。
- **K3_M2_D273 EMA0.99 は 5k 3seed で M3_D240 EMA とほぼ同等 (val -0.002/test +0.002)**。
  M2 は MAC 293,475 (0.0995x) をほぼ使い切り、M3 は MAC 234,240 (0.0794x) で 20% 少ない計算。

### この追加分の失敗・停止
- `mm_long_v3` の K3_M3_D240 EMA0.99 10k が 3 ジョブ並列中に step ~8000-10000 で
  `CUDA error: an illegal memory access`、後続の EMA0.98 5k も同一プロセスで連鎖失敗
  (val=None のエラー JSON を保存、再試行せず)。長時間/並列では 2 ジョブ以下推奨。
- `mm_cycle_v1` は最初の M2_D273 continuous cycle の大幅悪化を受けて残りを停止。
- `mm_emb_v1` は 0.5/0.75/1.5 の 3 config 後に停止 (2.0/1.25 未実行)。

### 融合推論カーネル (`fused_mm_inference_v1.py`)
PyTorch 同梱の `nvrtc64_120_0.dll` を ctypes で呼び CUDA C を PTX にコンパイルし、
`nvcuda.dll` (CUDA Driver API) でロード・実行。1024 threads/block を 1 シーケンスに割り当て、
転置 W/head のコアレス読み (`__ldg` + 4 アキュムレータ展開)、RMSNorm/GELU/feedback を
1 カーネル内で実行。PyTorch モデルとの最大絶対誤差 **5.36e-7**。
- 単独 GPU, batch1 seq64, random weights: kernel **0.001822 s/batch** vs TF d384 eager 0.003348 s/batch
  → **1.84x 高速** (`inference_speed_mm_kernel_v1.json`)。
- batch32 seq64: kernel **0.001756 s/batch** vs TF eager 0.003074 s/batch → **1.75x 高速**。
- torch CUDA graph (0.00497 s) より約 2.7x 高速だが、**目標 ≥3x には依然未達**。
  TF eager の実測は実行毎に 0.00221-0.00335 s と変動。random weights・full forward・
  TF は KV cache なしの比較であり、equal-quality trained 推論の証明ではない。
- `fused_mm_inference_v2.py`: 8 blocks/sequence + global software barrier 版も実装・検証
  (max diff 5.96e-7)。単独では batch1 0.002025 vs TF eager 0.003102 s = 1.53x で v1 の
  1.84x より遅く、grid barrier/30-lane 利用率のオーバーヘッドが勝った (改善せず)。
  fp16 重みや cooperative grid 最適化は未実施。

### Wave 17 追記: 融合カーネル v3 と interleaved 比較 (`inference_speed_compare_v1.py`)
- `fused_mm_inference_v3.py`: W/head を row-major に保持し float4 16B ベクトルロード +
  4 アキュムレータで計算する単一 block カーネル。PyTorch との最大誤差 **5.36e-7**。
  interleaved 比較では batch1 min 2.395 ms / med 4.817 ms で v1 より遅かった
  (row-major は各 thread が異なる行を読むため warp 内メモリトランザクションが不利、負の結果)。
- `inference_speed_compare_v1.py` で全実装を round-robin 交錯・7 rounds 測定 (共有 GPU に
  他プロセス負荷があるため min/median 併記; random weights, batch1/32 seq64):
  - batch1: `mm_v1_sb_kernel` min **1.500 ms** / med 2.982 ms、`mm_v2_mb_kernel` min **1.565 ms** /
    med 2.621 ms、`tf_eager` min 2.978 ms / med 3.934 ms、`mm_v3_rm_kernel` min 2.395 ms、
    `mm_torch_graph` min 4.288 ms、`mm_torch_eager` min 145.5 ms。
    → 最良 min 比 **1.985x** (v1) / median 比 1.501x (v2; min 1.903x)。**≥3x は未達**。
  - batch32: `mm_v1_sb_kernel` min 3.123 ms (TF eager min 3.742 ms, 1.198x; median 1.666x)、
    `mm_v3_rm_kernel` 5.872 ms、`mm_torch_graph` 11.34 ms。v2 multi-block は batch32 では
    256 blocks 必要で deadlock するため未実行。
  - 結果は `inference_speed_compare_v1.json`。共有 GPU 負荷の変動が大きく median は
    外部負荷の影響を受けやすい。fp16/cooperative 最適化は未実施。

## Wave 18: input-bottleneck 新ベスト上での HP/アーキ再チューニング (2k, EMA0.99)

基準: e_in=32 D266, lr3e-3→3e-4 cosine, EMA0.99, orth init, full head, gate なし = 2.4750/2.3615 (seed0)。

### LR / optimizer sweep
| config | val_bpc | test_bpc | 備考 |
|---|---|---|---|
| lr2e-3 | 2.4912 | 2.3784 | 低すぎ |
| lr2.5e-3 | 2.4830 | 2.3744 | 低すぎ |
| **lr3e-3 (baseline)** | **2.4750** | **2.3615** | 最良 |
| lr3.5e-3 | 2.4812 | 2.3627 | val 悪化 |
| lr4e-3 | 2.4820 | 2.3676 | 悪化 |
| lr3e-3 wd0.01 | 2.4751 | 2.3608 | baseline と同等 (test -0.0007) |
| lr3e-3 min1.5e-4 | 2.4792 | 2.3674 | 悪化 |

### Architecture / EMA sweep
| config | val_bpc | test_bpc | params | 備考 |
|---|---|---|---|---|
| z_bias | 2.4807 | 2.3698 | 297,856 | 悪化 |
| post_bias | 2.4797 | 2.3683 | 297,856 | 悪化 |
| step_gamma | 2.4787 | 2.3706 | 298,122 | 悪化 |
| gauss_init | 2.4884 | 2.3752 | 297,590 | orth init が良い |
| EMA0.995 | 2.4783 | 2.3656 | 297,590 | 0.99 より悪い |
| EMA0.98 | 2.4756 | 2.3622 | 297,590 | 0.99 とほぼ同等 |
| clip2 | 2.4779 | 2.3714 | 297,590 | 悪化 |

### Gated carry (StateHead/Reverb に触発; h_new = g*a + (1-g)*prev_h)
| config | val_bpc | test_bpc | params | 備考 |
|---|---|---|---|---|
| gate_h_0.95 | 2.4854 | 2.3704 | 298,122 | 悪化 |
| gate_a_0.95 | 2.4826 | 2.3691 | 298,122 | 悪化 |
| gate_static_0.95 | 2.4864 | 2.3680 | 297,856 | 悪化 |
| gate_h_0.5 | 2.5175 | 2.4142 | 298,122 | 大幅悪化 |
| gate_a_0.5 | 2.5139 | 2.4122 | 298,122 | 大幅悪化 |
| gate_static_0.5 | 2.5238 | 2.4182 | 297,856 | 大幅悪化 |

**結論**: 新形状 e32 D266 でも lr3e-3 / EMA0.99 / orth init / gateなし / biasなし が最良で、
追加した bias/step_gamma/gauss/ゲートはすべて改善なし (負の結果として保存)。wd0.01 は seed0 で
2.4751/2.3608 と同等。長 horizon の中間点 20k step (EMA0.99) は **2.2214/2.1012**
(wall 381s solo) で、5k 2.3403/2.2290 → 10k 2.2714/2.1590 → 20k 2.2214/2.1012 →
40k 2.1803/2.0484 と単調に改善。

### 文献メモ (2026-12-29)
- Kronecker Embeddings (arXiv:2605.29459), EmByte (EMNLP 2025 findings): 入力側 embedding の構造化・
  低ランク圧縮で入力パラメータを削減する方向。本探索の input bottleneck (256×e_in→e_in×D) は
  その最も単純な低ランク版で、削減分を W の幅 D に回して 2k/5k/10k で実益を確認した。
- Kathleen/Reverb (arXiv:2608.04678), StateHead (BabyLM 2026), Streaming Recurrent Memory
  (arXiv:2610.34833): 内容依存の減衰ゲート・多時間スケール状態・固定状態 recurrent LM。
  ゲート付きキャリーは本研究の dense 遷移モデルでは 2k で悪化 (上表)。固定長状態の長距離想起の
  弱さは文献と整合的で、本研究でも context は 64 固定の short-horizon 評価。
- 非線形 GELU 遷移は parallel scan 不可のため、Reverb/StateHead の fast scan は直接応用できない。
  線形遷移に戻すと scan で推論高速化できるが、既存メモリ容量 sim / 低ランク実験では dense 非線形が
  予測性能で優位だった。

## Wave 16: input bottleneck による幅拡大 (2k/5k/10k で大幅改善)

動機: full untied embedding は 256×D = 61,440 params (D240) を消費する。
埋め込み行列を低ランク分解 `emb(256×e_in) @ inp(e_in×D)` にすると params が
256e_in + e_in D になり、余った予算を W の幅 D に回せる (head はフル保持)。

予算式 (M3 K3, full head, gamma, bias, EMA0.99, lr3e-3→3e-4, batch16 seq64):
params = 3D² + (e_in+257)D + 256e_in + 256 <= 298,368; MAC = 3D² + (e_in+256)D <= 294,912。

| config (2k, seed0) | e_in | D | params | MAC | val_bpc | test_bpc |
|---|---|---|---|---|---|---|
| **in32_D266** | **32** | **266** | **297,590** | **288,876** | **2.4750** | **2.3615** |
| in36_D265 | 36 | 265 | 297,792 | 288,055 | 2.4802 | 2.3675 |
| in40_D264 | 40 | 264 | 297,992 | 287,232 | 2.4815 | 2.3703 |
| in44_D263 | 44 | 263 | 298,190 | 286,407 | 2.4811 | 2.3735 |
| in48_D261 | 48 | 261 | 296,512 | 283,707 | 2.4852 | 2.3773 |
| in28_D267 | 28 | 267 | 297,386 | 289,695 | 2.4827 | 2.3791 |
| in24_D268 | 24 | 268 | 297,180 | 290,512 | 2.4832 | 2.3716 |
| in16_D270 | 16 | 270 | 296,762 | 292,140 | 2.4866 | 2.3759 |
| in64_D257 | 64 | 257 | 297,284 | 280,387 | 2.4932 | 2.3805 |
| in96_D248 | 96 | 248 | 296,888 | 271,808 | 2.4983 | 2.3907 |
| in8_D272 | 8 | 272 | 296,336 | 293,760 | 2.5078 | 2.3946 |
| in4_D273 | 4 | 273 | 296,120 | 294,567 | 2.5610 | 2.4407 |
| in16_eh64_D290 (both bottleneck) | 16/64 | 290 | 296,526 | 291,884 | 2.4868 | 2.3757 |
| in32_eh64_D286 | 32/64 | 286 | 297,962 | 289,228 | 2.4855 | 2.3806 |
| in16_eh32_D300 | 16/32 | 300 | 297,244 | 292,592 | 2.4921 | 2.3855 |
| K4_M3_D253_in16_eh64 | 16/64 | 253 | 233,256 | 292,660 | 2.5272 | 2.4306 |
| K3_M2_D291_in16_eh64 | 16/64 | 291 | 213,669 | 293,707 | 2.5140 | 2.3958 |

- **3-seed 確認 (e32 D266, EMA0.99, 2k)**:
  seed0 2.4750/2.3615, seed1 2.4759/2.3651, seed2 2.4797/2.3731
  → **val 2.4768 ± 0.0025 / test 2.3666 ± 0.0059**。
- 3-seed 確認 (e36 D265): seed0 2.4802/2.3675, seed1 2.4785/2.3643, seed2 2.4722/2.3716
  → val 2.4770 ± 0.0042 / test 2.3678 ± 0.0036。e32 と同等だが test は e32 が僅かに良い。
- **長 horizon (e32 D266, EMA0.99, seed0)**:
  - 5k: **2.3403 / 2.2290**
  - 10k (10.24M tokens): **2.2714 / 2.1590**
    → 同一トークン数の lr 調整済み TF b32 5k lr1e-3 (2.2824/2.1554) とほぼ同等
      (val は -0.0110 上、test は +0.0036 下)。params 297,590 = 0.0997x, MAC 288,876 = 0.0980x。
  - 40k (40.96M tokens): **2.1803 / 2.0484** (wall 740s)。同一トークンの TF b32 20k lr3e-4
    (2.1419/1.9978) には +0.0384/+0.0506 劣るが、旧 M2 EMA 40k 2.2052/2.0875 から
    -0.0249/-0.0391 改善。`mm_inbot_long_v2_e32_D266_ema0.99_40k.json`。
- その他の対照 (M3 D240): residual_mix 0.05 = 2.5019/2.3948、0.1 = 2.5107/2.4008、
  0.25 = 2.5035/2.3928 (改善なし)。gauss_init と z_bias/post_bias/step_gamma は
  途中停止 (JSON なし、結果なし)。input bottleneck の e_in は 32-44 が plateau で、
  小さすぎ (4/8) も大きすぎ (64/96) も悪化。head bottleneck 併用は悪化。

## Wave 19: 文脈長外挿と低データ効率 (2026-12-29, input-bottleneck e32 D266)

### 文脈長外挿 (`inference_context_extrapolation_v1.py`, `context_extrapolation_fair_v1.py`)
10k steps の e32 D266 EMA0.99 チェックポイントを seq=64 で学習したまま、無再学習・位置埋め込みなし・
固定状態 (266 floats)・同一 per-token MAC (288,876) で評価系列長を伸ばす:
| eval seq | val_bpc | test_bpc |
|---|---|---|
| 16 | 2.5018 | 2.3144 |
| 32 | 2.3960 | 2.1734 |
| 64 (train length) | 2.2714 | 2.1590 |
| 128 | 2.2632 | 2.0983 |
| 256 | 2.2321 | 2.1015 |
| 512 | 2.2123 | 2.0602 |

- 生の評価は seq ごとにサンプル窓が変わるため、**同一 512-token 窓**で連続状態 vs 64 ごとリセットを
  比較 (`context_extrapolation_fair_v1.json`, 16 batches × 16 = 114,688 tail tokens):
  - 位置 0..63 の logits は完全一致 (max diff 0.0) — 学習時と同じ演算。
  - 位置 64..511 の bpc: val **2.2390 (連続) vs 2.3052 (リセット)** = **-0.0662**、
    test **2.1040 vs 2.1758** = **-0.0717**。学習長 64 を超えて状態が有効に働く。
- 比較: TF d384 (ctx=64, 学習絶対位置埋め込み) に seq=128 を入力すると position index out of range で
  `CUDA error: device-side assert triggered` (JSON に記録)。注意: これは分布内言語での文脈長外挿であり、
  未知データ生成能力の証明ではない。KV キャッシュは不要で状態は 266 floats 固定のまま。

### 低データ効率 (`run_data_efficiency_v1.py`)
20MB enwik8 の train 先頭 **1,000,000 bytes** だけで 5,000 step (batch16 seq64, 5.12M tokens) 学習し、
フル val/test (それぞれ ~1MB) で評価 (seed0):
| model | params | MAC/token | val_bpc | test_bpc |
|---|---|---|---|---|
| e32 D266 M3 K3 EMA0.99 (cosine lr3e-3→3e-4) | 297,590 (0.0997x) | 288,876 (0.0980x) | **2.5098** | **2.3860** |
| TF d384 L2 ff1024 ctx64 (AdamW const lr1e-3) | 2,983,680 | 2,949,120 | 2.5780 | 2.4552 |
→ 同じ 5k step / トークン数で、ours が **-0.0682 / -0.0692 bpc** 良い。フル train (18MB) 5k では
ours 2.3403/2.2290 vs TF b16 5k lr1e-3 2.3977/2.2901 (-0.0574/-0.0611) だったので、低データ側で
優位が縮まず僅かに拡大。※ TF は subset 上で lr 未調整・constant AdamW、ours は cosine tuned、
single seed であり厳密な同条件比較ではない。held-out 全体評価なので 1MB 学習データ外への汎化を見ている。

## Wave 20: feedback 多チャネル・内側注入・学習系列長 (2026-12-29)

基準 e32 D266 M3 K3 EMA0.99 lr3e-3 (2k) = 2.4750/2.3615。

### feedback 幅 / inner injection (params/MAC 不変, 2k)
| config | val_bpc | test_bpc | 備考 |
|---|---|---|---|
| **fb_k=1 (baseline)** | **2.4750** | **2.3615** | 最良 |
| fb_k=2 | 2.4831 | 2.3675 | 悪化 |
| fb_k=4 | 2.4894 | 2.3750 | 悪化 |
| fb_k=8 | 2.4789 | 2.3740 | 悪化 |
| fb_k=16 | 2.4780 | 2.3724 | 悪化 |
| inject_each_inner | 2.4968 | 2.3907 | 悪化 |
| fb_k=4 + inject_each | 2.4928 | 2.3860 | 悪化 |
→ 1-bit feedback + token embedding 1 回注入が最良。feedback を増やすと inner step 間の状態が
不安定化する (もしくは 1 bit の固定読み出し制約が正則化として効いている)。

### 学習系列長 seq=128 vs seq=64 (同一 10.24M tokens, 同一評価サンプリング)
seq64 は 10,000 step × batch16 × seq64、seq128 は 5,000 step × batch16 × seq128
(どちらも 10.24M tokens; seq128 は optimizer step 半減)、EMA0.99、lr3e-3→3e-4。
評価は evaluate(batch16, batches16, seed1234) で両者同一窓:
| trained seq | eval seq64 | eval seq128 | eval seq256 |
|---|---|---|---|
| **seq64 (10k steps)** | **2.2867 / 2.1260** | **2.2753 / 2.0961** | **2.2279 / 2.1291** |
| seq128 (5k steps) | 2.3067 / 2.1499 | 2.2899 / 2.1120 | 2.2344 / 2.1393 |
→ seq128 学習は全評価長で悪化 (optimizer step 半減の影響が大きく、系列長延長の利得なし)。
seq64 学習でも eval seq128/256 で性能が改善する文脈外挿は前 Wave 19 のチェックポイントで確認済み
(評価時状態継続のみで学習不要)。

## Wave 21: readout token-embedding shortcut (2026-12-29, 2k EMA0.99)

h_read = h_final + lambda * tok_add を head 入力のみに適用 (状態 h の遷移には使わない)。
固定 lambda は 0 params、learnable scalar は +1 param (297,591 <= 298,368)、MAC 不変。

| config | val_bpc | test_bpc | learned λ |
|---|---|---|---|
| baseline (lambda=0) | **2.4750** | **2.3615** | - |
| skip 0.25 | 2.4780 | 2.3650 | - |
| skip 0.5 | 2.4903 | 2.3772 | - |
| skip 1.0 | 2.4953 | 2.3879 | - |
| skip 2.0 | 2.5126 | 2.3969 | - |
| learnable init 0 | 2.4785 | 2.3635 | -0.0611 |
| learnable init 1 | 2.4963 | 2.3862 | +0.4310 |

→ 全 config で悪化。head は再帰状態 h だけを読む方が良く、raw token embedding の直接ショートカットは
学習を阻害する (learnable もほぼ 0 付近へ後退)。負の結果として保存。

## Wave 22: 60k step 学習スケーリング (e32 D266 EMA0.99, seed0)

`run_mm_inbot_long_60k_v1.py`: 60,000 step × batch16 × seq64 = 61.44M tokens、lr3e-3→3e-4 cosine、EMA0.99。
| steps | tokens | val_bpc | test_bpc | wall |
|---|---|---|---|---|
| 5,000 | 5.12M | 2.3403 | 2.2290 | - |
| 10,000 | 10.24M | 2.2714 | 2.1590 | - |
| 20,000 | 20.48M | 2.2214 | 2.1012 | 381s |
| 40,000 | 40.96M | 2.1803 | 2.0484 | 740s |
| **60,000** | **61.44M** | **2.1595** | **2.0436** | **1083s** |

- 40k→60k で val -0.0208 / test -0.0048 (test の改善は減速)。同一トークン数の比較ではないが、
  TF b32 20k lr3e-4 (40.96M tokens) 2.1419/1.9978 に対し 60k (1.5x tokens) で
  val +0.0176 / test +0.0458 とまだ劣る。params 297,590 / MAC 288,876 は変わらない。
- 60k チェックポイントを保存: `C:\Users\junny\AppData\Local\Temp\opencode\mm_inbot_ckpt_e32_D266_60k.pt`。

## Wave 23: batch 学習効率・250KB 低データ・60k 文脈外挿 (2026-12-29)

### batch size 比較 (e32 D266, EMA0.99, 全て 40.96M tokens, lr3e-3→3e-4)
| config | steps | batch | val_bpc | test_bpc | wall |
|---|---:|---:|---:|---:|---:|
| **b16** | 40,000 | 16 | **2.1803** | **2.0484** | 740s |
| b32 | 20,000 | 32 | 2.1828 | 2.0649 | 721s |
| b64 | 10,000 | 64 | 2.1919 | 2.0733 | 532s |
→ 大 batch は wall を約 1.4x 短縮 (b64) できるが test が +0.016〜0.025 悪化。batch16 が品質最良
(b32 は val 同等・test +0.017)。学習スループットだけなら b64 が有利というトレードオフ。

### さらに低データ: train 250KB のみ 5k step (5.12M tokens)
| model | params | MAC | val_bpc | test_bpc |
|---|---:|---:|---:|---:|
| e32 D266 M3 K3 EMA0.99 | 297,590 (0.0997x) | 288,876 (0.0980x) | **3.1181** | **2.9860** |
| TF d384 ctx64 | 2,983,680 | 2,949,120 | 3.5875 | 3.4363 |
→ **-0.4694 / -0.4503 bpc**。1MB では -0.0682/-0.0692、full 18MB では -0.0574/-0.0611 だったので、
データが減るほど ours の相対優位が大きくなる (TF 3M params が 250KB で過学習しやすい)。
※ single seed、TF は constant AdamW lr1e-3 で subset 未調整、ours は cosine tuned の注意付き。

### 60k チェックポイントでの文脈外挿 (matched windows; 初出64位置 logits max diff 0.0)
| eval seq | split | continuous bpc | reset-every-64 bpc | delta |
|---:|---|---:|---:|---:|
| 512 | val | 2.1302 | 2.2076 | **-0.0774** |
| 512 | test | 1.9834 | 2.0638 | **-0.0804** |
| 1024 | val | 2.1030 | 2.1783 | **-0.0753** |
| 1024 | test | 2.0092 | 2.0907 | **-0.0816** |
→ 60k モデルでも seq=64 学習のまま 1024 token (16x) まで状態継続が有効。tail tokens val/test
各 57,344 (512) / 122,880 (1024)。params 297,590 / MAC 288,876 / state 266 floats 固定。
（raw eval seq64 の 2.1595/2.0436 と比べ、seq1024 continuous は 2.1030/2.0092 とさらに低い）

### 速度の文脈スケーリング (inconclusive / shared GPU noise)
`inference_speed_context_scaling_v1.py` を共有 GPU で測定したところ、TF eager (ctx=512) は
seq64 2.17ms → seq512 2.34ms と全トークン並列でほぼ伸びない一方、単一block融合カーネル v1 は
seq64 7.45ms (外部GPU負荷で以前の interleaved min 1.50ms から悪化) → seq512 18.54ms と線形増加。
ただし外部プロセスが GPU を使用しており単一 SM カーネルの計測は不安定。TF の full-forward は
トークン並列性で長文脈に強いため、decode (KV cache あり) を含む公平な速度比較と複数 SM カーネル
最適化が別途必要。速度 ≥3x は未達のまま。

## Wave 24: 60k モデルのフル長文脈評価と 80k warm-restart 継続学習 (2026-12-29)

### 60k モデルの held-out 長文脈評価 (`eval_60k_context_full_v1.py`)
同じ eval protocol (batch16, batches16, seed1234) で seq 長を変えてフル評価:
| eval seq | val_bpc | test_bpc |
|---:|---:|---:|
| 64 | 2.1724 | 2.0148 |
| 128 | 2.1592 | 1.9707 |
| 256 | 2.1097 | 1.9901 |
| 512 | 2.0743 | 1.9546 |
| 1024 | 2.1294 | 1.9290 |
※ seq ごとにサンプル窓が変わるため val は非単調 (1024 でやや上昇)、test は概ね単調改善。
評価窓が異なる点に注意。それでも seq512/1024 では test **1.93-1.95**、val **2.07-2.13** に到達し、
標準 seq64 protocol の TF d384 20k lr3e-4 (2.1419/1.9978) と同水準〜上 (ただし ours 60k は
61.44M tokens、seq512/1024 は分布内長文脈、TF は 40.96M tokens ctx64)。

### 80k warm-restart 継続学習 (`run_mm_inbot_continue_80k_v1.py`)
60k EMA チェックポイントから 20,000 step 追加学習 (batch16 seq64, lr 1e-3→1e-4 cosine,
EMA0.99, wall 437s; 合計 80k step = 81.92M tokens):
| model | steps | val_bpc | test_bpc |
|---|---:|---:|---:|
| 60k single cosine | 60,000 | 2.1595 | 2.0436 |
| **60k + 20k warm-restart lr1e-3→1e-4** | **80,000** | **2.1427** | **2.0253** |
→ **-0.0168 / -0.0183** 改善。標準 seq64 で val は TF d384 20k lr3e-4 (2.1419) とほぼ並び、
test は +0.0275 劣る (TF 40.96M tokens、ours 81.92M tokens; params 297,590=0.0997x、
MAC 288,876=0.0980x)。80k モデルの seq512/1024 held-out 評価 (`eval_80k_context_full_v1.json`):
| eval seq | val_bpc | test_bpc |
|---:|---:|---:|
| 512 | 2.0588 | 1.9370 |
| 1024 | 2.1146 | 1.9092 |
(60k の 2.0743/1.9546, 2.1294/1.9290 から更に改善。test は 1.9092。ただし eval protocol は
batch16/batches16/seed1234、seq ごとに窓が異なり、訓練 tokens 81.92M、分布内長文脈。)

## Wave 25: 同予算 (~300k params, MAC<=295k) アーキテクチャ横断比較 (2k, seed0)
大半は batch16 seq64, Adam cosine lr3e-3→3e-4, EMA0.99, CUDA-graph trainer、TF 小モデルのみ
AdamW lr1e-3 constant, eager (baseline 流儀)。すべて derived、NOT Original ARC。

| family / config | params | MAC | val_bpc | test_bpc |
|---|---:|---:|---:|---:|
| **dense multi-matrix M3 K3 D266 e_in32** (best) | 297,590 | 288,876 | **2.4750** | **2.3615** |
| GRU 2L D160 e32 | 297,088 | 209,920 | 2.7173 | 2.6341 |
| GRU 1L D256 e32 | 296,704 | 286,720 | 2.7333 | 2.6501 |
| GRU 1L D240 e32 | 267,168 | 257,280 | 2.7447 | 2.6674 |
| GRU 3L D120 e32 | 268,848 | 171,840 | 2.8634 | 2.7964 |
| LSTM 1L D224 e32 | 296,960 | 286,720 | 2.8751 | 2.7976 |
| LSTM 1L D216 e32 | 279,744 | 269,568 | 2.9067 | 2.8406 |
| LSTM 2L D136 e32 | 284,800 | 200,192 | 3.0527 | 2.9809 |
| LSTM 3L D104 e32 | 267,200 | 169,728 | 3.5381 | 3.5098 |
| TF small d112 L2 ff224 ctx64 | 268,160 | 258,048 | 3.0102 | 2.9390 |
| TF small d128 L1 ff320 ctx64 | 223,168 | 196,608 | 3.0691 | 3.0070 |
| TF small d128 L1 ff256 ctx64 | 206,720 | 180,224 | 3.0904 | 3.0270 |
| TF small d96 L2 ff192 ctx64 | 205,312 | 196,608 | 3.0906 | 3.0297 |
| gated diagonal D900 e32 noout | 298,248 | 288,000 | 3.0138 | 2.9487 |
| gated diagonal D512 e32 out+norm | 190,720 | 180,224 | 2.9288 | 2.8590 |
| linear attention H8 dk64 dv64 gate+norm | 206,088 | 262,144 | 3.1155 | 3.0367 |
| delta-rule H4 dk96 dv96 gate+norm | 156,680 | 258,048 | NaN | NaN (lr3e-3 で発散) |

- 同予算では **dense multi-matrix が 2位 GRU2 (2.7173/2.6341) に val -0.24 の大差**。
  GRU は training が 2k step 7-10s (cuDNN) と非常に速い vs dense multi-matrix ~100s
  (Python inner loop) で、**学習効率は GRU、品質/パラメータ再利用は dense multi-matrix** の対照。
- linear attention / delta は H8 3.1155、delta は lr3e-3 で NaN (低 lr 未探索)。
- gated diagonal (StateHead 風) は 2.93-3.01、small TF は 3.01-3.09、GRU/LSTM は 2.72-3.54。
- 途中停止 (JSON なし): gated diag 残り D768/D810/D600、linear attn H4_112/H8_nogate/nodecay
  (H8_delta は予算ちょうどまで計算したがクラッシュ前に未完)。負の結果として記録。

## Wave 26: 新ベスト K2_M2_D315 発見 (frontier topology sweep) + 負の結果 (preact/norm位置, low-rank遷移)
すべて derived / NOT Original ARC、2k steps seed0 (3seed validation あり)、batch16 seq64、
Adam cosine lr3e-3→3e-4, EMA0.99, CUDA-graph trainer。

### 26a. preactivation residual / norm 位置 (K3_M3_D266 e_in32, `mm_inbot_resnorm_v1_*`)
| variant | val_bpc | test_bpc |
|---|---:|---:|
| base (RMSNorm on z, no residual) | **2.4750** | **2.3615** |
| preact residual 0.25 (z += 0.25*h) | 2.4817 | 2.3747 |
| preact residual 0.5 | 2.4854 | 2.3758 |
| preact residual 1.0 | 2.5012 | 2.3890 |
| pre-norm on h (before W) | 2.5155 | 2.4046 |
| pre-norm + res0.5 | 2.5277 | 2.4212 |
| pre-norm + res1.0 | 2.5517 | 2.4496 |
→ すべてベースより悪化。preactivation residual / pre-norm は不採用。

### 26b. low-rank dense transition `W_i = U_i V_i` (rank r, larger D, `lowrank_mm_v1_*`)
| config | params | MAC | val_bpc | test_bpc |
|---|---:|---:|---:|---:|
| D384 r76 M3 in3 | 294,528 | 285,696 | **2.6556** | **2.5606** |
| D432 r60 M3 in3 | 288,816 | 279,936 | 2.6675 | 2.5757 |
| D384 r64 M2 in3 | 217,728 | 258,048 | 2.6734 | 2.5869 |
| D448 r59 M3 in3 | 296,512 | 287,616 | 2.6762 | 2.5855 |
| D384 r64 M3 in3 | 266,880 | 258,048 | 2.6811 | 2.6005 |
| D320 r64 M4 in4 | 264,768 | 256,000 | 2.7262 | 2.6476 |
| D512 r44 M3 in3 | 291,584 | 282,624 | 2.7314 | 2.6504 |
| D360 r64 M2 in4 | 204,648 | 288,000 | 2.7690 | 2.6975 |
→ 最良 r76 でも dense 2.4750 に +0.18 劣る。rank ボトルネックは容量を失い、D 拡大で補えない。

### 26c. frontier topology sweep: M=I で予算上限まで D を取る (`mm_frontier_v1_*`, e_in32)
| config | params | MAC | val_bpc | test_bpc | 2k wall |
|---|---:|---:|---:|---:|---:|
| K1_M1_D412 | 297,260 | 288,400 | 2.5488 | 2.4445 | 55s |
| **K2_M2_D315** | **297,933** | **289,170** | **2.4531** | **2.3535** | 78s |
| K3_M3_D266 (旧ベスト) | 297,590 | 288,876 | 2.4750 | 2.3615 | 94s |
| K4_M4_D235 | 297,263 | 288,580 | 2.5101 | 2.4034 | 112s |
| K5_M5_D213 | 296,850 | 288,189 | 2.5625 | 2.4520 | 144s |
| K6_M6_D197 | 298,235 | 289,590 | 2.6103 | 2.5121 | 174s |
| K7_M7_D183 | 295,758 | 287,127 | 2.6420 | 2.5449 | 180s |
- 逆 U 字で **K2_M2_D315 が K3 を val -0.0219 / test -0.0080 上回る**。K1 は最短学習 (55s) だが +0.074 劣る。K4 以降は悪化。
- K3 anchor 再実行は 2.4750/2.3615 で完全再現 (設定一致確認)。

### 26d. K2_M2_D315 3-seed validation (`mm_k2_validate_v1_*`)
| seed | val_bpc | test_bpc |
|---|---:|---:|
| 0 | 2.4531 | 2.3535 |
| 1 | 2.4609 | 2.3547 |
| 2 | 2.4604 | 2.3608 |
| **mean±sd (ddof=1)** | **2.4582 ± 0.0044** | **2.3563 ± 0.0040** |
旧ベスト K3_M3_D266 3-seed (2.4768±0.0025 / 2.3666±0.0059) に対し
**val -0.0186 / test -0.0103 bpc 改善**。params 297,933 (0.09985×), MAC 289,170 (0.09805×),
state 315 floats, KV なし。seed 差を超えて安定した改善。
- 10k steps (seed0, cosine lr3e-3→3e-4, EMA0.99, wall 269s): **val 2.2597 / test 2.1532**。
  旧ベスト K3_M3_D266 10k (2.2714 / 2.1590) より val -0.0117 / test -0.0058 改善。
  TF d384 b32 5k lr1e-3 (2.2824/2.1554) と比べ val -0.0227 / test -0.0022。

### 26e. K2 M=2,I=2 での input bottleneck e_in と D のトレードオフ (`mm_k2_validate_v1_D318/321/323_*`)
| config | params | MAC | val_bpc | test_bpc |
|---|---:|---:|---:|---:|
| **D315 e_in32 (K2 best)** | 297,933 | 289,170 | **2.4531** | **2.3535** |
| D318 e_in24 | 298,006 | 291,288 | 2.4770 | 2.3619 |
| D321 e_in16 | 298,067 | 293,394 | 2.4776 | 2.3724 |
| D323 e_in8 | 296,557 | 293,930 | 2.4981 | 2.3928 |
→ D を +3〜8 増やして e_in を削るより e_in32 を維持する方が良い (all worse)。

## Wave 27: 実行効率 (推論) — K3/K2/K1 向け融合カーネル v5/v6/v7
`fused_mm_inference_v5/v6/v7.py`、random weights, batch1/32 seq64, TF d384/L2/ff1024 eager (KVなし) 比較。
共有 GPU のため min/median 変動大 (TF eager batch1 min 1.33–2.63ms, median 1.5–3.8ms)。
- **v5**: 最初の e32 D266 対応 (sb warp-per-output, mb 16-block shared-weight、E2=emb@inp^T 前計算)。
  正しさ diff ~5e-7。sb はループ未展開で MLP 低く K3 6.6ms/batch1 と遅い。mb K3 2.36ms, K2 1.75ms, K1 1.38ms。
- **v6**: sb を v1 型 thread-per-output + 4-way ILP (転置 Wt) に変更、mb barrier を tight-spin 化し
  h/psq 読みを `__ldcg` に。T=8/64 検証 diff ≤1.3e-6。
  - K3: sb 2.67ms (6.6→2.7), batch32 sb 2.25ms vs TF 2.48ms (min 1.10×); mb 1.70–1.81ms (min 1.55×, med 2.13×; TF 外れ値回)。
  - K2: mb 1.59ms (min 0.87×, med 0.98×; TF min 1.38ms)。
  - K1: mb 1.25–1.27ms (min 1.07×, med 1.21×; TF min 1.33ms)。
- **v7**: barrier counter を別 128B cache line に分離、P/threads/shared 再調整。
  P=16 設定では v6 と同等かやや悪化 (K3 mb 2.19–2.26ms, K2 1.72ms, K1 1.28ms; noise 大)。
  P=12 (K2/K3) や P=8 (K1, head L2 読み) は barrier 減より compute 増で悪化。
  K1 P=8 は RP=52>32 の sq 還元漏れバグ (diff 0.73) を検出し `#if RP>32` で修正、P=16 で再検証 (diff 3.6e-7)。
  v7 P=16 の最高: K1 mb median 1.28ms vs TF median 2.84ms = **2.21× median / 1.10× min**。
- **3× 速度目標は NOT ACHIEVED**。batch1 seq64 は 64 step × (grid barrier 2×inner+2 回) の同期律速で、
  TF eager は系列方向を並列 GEMM するため単純融合カーネルでは 3× に届かない。
  3× には barrier 削減 (単一 SM 保持/協調 launch/低精度化) や KV-cache decode など別プロトコル検討が必要。
  KV-cache-aware TF decode 比較は未実施 (今後の課題)。shared-GPU noise のため数値は方向性のみ。

## Wave 28: scaling 測定 (width / topology x budget / tokens / context / TF reference)
すべて derived / NOT Original ARC、seed0、特記なければ 2k steps / batch16 / seq64 /
Adam cosine lr3e-3→3e-4 / EMA0.99。`run_scaling_width_v1.py`, `run_scaling_topology_v1.py`,
`run_scaling_tokens_v1.py`, `run_scaling_tf_v1.py`, `eval_k2_10k_context_v1.py`,
`context_extrapolation_k2_10k_fair_v1.py`, 統合 `summarize_scaling_v1.py` →
`SCALING_REPORT.md`, `results/scaling_v1_summary.json`。D>315 や scale s>1 は目標予算外の
scaling 診断であり target 主張ではない。

### 28a. width scaling (K2_M2_I2 e_in32, D=64..640)
| D | params | MAC | val_bpc | test_bpc | wall(s) |
|---:|---:|---:|---:|---:|---:|
| 64 | 35,136 | 26,624 | 3.1073 | 3.0388 | 67.8 |
| 128 | 78,208 | 69,632 | 2.7846 | 2.7015 | 56.4 |
| 192 | 137,664 | 129,024 | 2.6099 | 2.5105 | 60.1 |
| 256 | 213,504 | 204,800 | 2.5238 | 2.4251 | 63.1 |
| 315 | 297,933 | 289,170 | 2.4531 | 2.3535 | 77.7 |
| 384 | 414,336 | 405,504 | 2.4266 | 2.3204 | 79.1 |
| 480 | 607,968 | 599,040 | 2.3954 | 2.2813 | 99.0 |
| 640 | 1,012,608 | 1,003,520 | 2.3590 | 2.2532 | 121.4 |
- 単調改善 (D64→640 で val -0.748 / test -0.786)。log10 MAC フィット: val **-0.472 bpc/decade** (R²=0.922),
  test -0.498 (R²=0.922)。目標予算内 D≤315 のみ: val **-0.633** (R²=0.986)。
- local slope は -0.77/decade (D64→128) → -0.16 (D480→640) と減衰 (固定 2k tokens での当然の収穫逓減;
  large D は未学習気味の可能性)。

### 28b. Transformer reference scaling (L2, ff=2d, ctx64, AdamW lr1e-3 const, 2k)
| d | params | MAC | val_bpc | test_bpc |
|---:|---:|---:|---:|---:|
| 48 | 65,920 | 61,440 | 3.5455 | 3.5117 |
| 64 | 104,192 | 98,304 | 3.3066 | 3.2504 |
| 96 | 205,312 | 196,608 | 3.0906 | 3.0297 |
| 128 | 339,200 | 327,680 | 2.9356 | 2.8700 |
| 192 | 705,280 | 688,128 | 2.7991 | 2.7157 |
| 256 | 1,202,432 | 1,179,648 | 2.7132 | 2.6291 |
| 384 | 2,589,952 | 2,555,904 | 2.6475 | 2.5597 |
- TF も滑らかに改善: val slope **-0.546 bpc/decade** (R²=0.937)。ただし同予算比較では ours が大幅に下:
  K2 D256 (213k/205k) 2.5238 vs TF d96 (205k/197k) 3.0906 (-0.567);
  K2 D315 (298k/289k) 2.4531 vs TF d128 (339k/328k) 2.9356 (-0.483);
  K2 D640 (1.01M/1.00M) 2.3590 vs TF d256 (1.20M/1.18M) 2.7132 (-0.354)。
  ※ TF は lr1e-3 constant の既存 baseline 流儀で、ours の cosine+EMA と学習処方は異なる。

### 28c. topology × budget scaling (M=I=K, D=s*baseD; base K1..K4 D=412,315,266,235)
各 scale で K1..K4 の params/MAC はほぼ等しい (s=0.5 ~90-110k, s=0.75 ~175-193k,
s=1.0 ~289k, s=1.5 ~560-606k; MAC 約 6.4× 範囲)。
| s | K1 val/test | K2 val/test | K3 val/test | K4 val/test | best |
|---:|---|---|---|---|---|
| 0.5 | 2.7651/2.6854 | **2.6869/2.5904** | 2.7036/2.6076 | 2.7252/2.6291 | K2 |
| 0.75 | 2.6329/2.5402 | **2.5454/2.4409** | 2.5530/2.4518 | 2.5872/2.4782 | K2 |
| 1.0 | 2.5488/2.4445 | **2.4531/2.3535** | 2.4750/2.3615 | 2.5101/2.4034 | K2 |
| 1.5 | 2.4625/2.3565 | **2.3920/2.2798** | 2.4189/2.2985 | 2.4536/2.3465 | K2 |
- **全 scale で K2 (M=I=2) が最良**。K2 の K3 に対する margin は val -0.008〜-0.027 で安定。
  budget が 6× 変わっても最適 topology は K2 のまま (scaling しても崩れない)。

### 28d. token/step scaling (K2_M2_D315, seed0)
| steps | tokens | val_bpc | test_bpc | wall(s) |
|---:|---:|---:|---:|---:|
| 1,000 | 1,024,000 | 2.5958 | 2.5001 | 40.8 |
| 2,000 | 2,048,000 | 2.4531 | 2.3535 | 77.7 |
| 5,000 | 5,120,000 | 2.3264 | 2.2219 | 165.3 |
| 10,000 | 10,240,000 | 2.2597 | 2.1532 | 269.0 |
| 20,000 | 20,480,000 | 2.2068 | 2.0931 | 463.9 |
- log10 tokens fit: val **-0.295 bpc/decade** (R²=0.967), test -0.308 (R²=0.970)。
  local slope は -0.47 (1k→2k) → -0.18 (10k→20k) と収穫逓減だが単調改善は継続。

### 28e. context-length scaling & fair control (K2_M2_D315 10k checkpoint, trained seq64)
- full held-out eval (batch16, batches16, seed1234; 60k K3 と同じ protocol):
  seq64 2.2757/2.1237, 128 2.2640/2.0912, 256 2.2125/2.1164, 512 **2.1915**/2.0841,
  1024 2.2451/**2.0544** (val は 512 最良、test は 1024 最良; 窓サンプル差で val は ±0.05 程度揺れる)。
- matched-window fair control (連続状態 vs 64 毎 reset; 先頭64 logits 差 0.0):
  seq512 val 2.2493 vs 2.3206 (**-0.0713**), test 2.1171 vs 2.1889 (**-0.0719**);
  seq1024 val 2.2114 vs 2.2815 (**-0.0702**), test 2.1384 vs 2.2149 (**-0.0765**)。
  10k でも 60k K3 (-0.075〜-0.082) と同程度の状態再利用 gain を確認。
- seq1024 の 64-token chunk 別 bpc (test): 2.219 → 1.999 と後半ほど低下
  (val chunks はサンプル noise で非単調)。長文脈で状態が実際に働くことを再確認。
- 限界: 単一 seed・enwik8 20MB bytes のみ・width/topology は 2k steps 固定 (large D は未学習気味)、
  TF reference は別学習処方、over-budget 点は診断のみ。frontier / 3× 等の最終目標は引き続き NOT ACHIEVED。

## Wave 29: 追加アーキテクチャレバー + scaling extras
すべて derived / NOT Original ARC。特記なければ seed0, 2k steps, batch16 seq64,
Adam cosine lr3e-3→3e-4, EMA0.99。`mm_extra_step_lm_v1.py`, `run_mm_extra_sweep_v1.py`,
`run_scaling_extra_v1.py`, `run_scaling_tf_tuned_v1.py`。詳細は `WAVE29_30_REPORT.md`。

### 29a. 追加アーキテクチャレバー (K2_M2_D315 baseline 2.4531/2.3535; 予算内チェック済み)
| variant | params | MAC | val_bpc | test_bpc |
|---|---:|---:|---:|---:|
| tanh activation | 297,933 | 289,170 | 2.6158 | 2.5340 |
| symmetric W | 297,933 | 289,170 | 2.5368 | 2.4328 |
| skew-symmetric W | 297,933 | 289,170 | 2.5424 | 2.4430 |
| row-normalized W | 297,933 | 289,170 | 2.4619 | 2.3557 |
| circulant W | 100,113 | 289,170 | 3.0010 | 2.9400 |
| learned feedback readout | 298,248 | 289,800 | 2.4557 | 2.3551 |
| causal depthwise conv k=4 | 298,061 | 289,266 | 2.4575 | 2.3558 |
| causal depthwise conv k=8 | 298,189 | 289,394 | 2.4566 | 2.3563 |
| dense D305 (cond baseline) | 282,643 | 273,890 | 2.4750 | 2.3717 |
| input-cond rank8 D305 | 287,587 | 283,714 | 2.4644 | 2.3608 |
| input-cond r6 D315 e_in24 | 297,193 | 294,258 | 2.4716 | 2.3552 |
- 新レバーで K2 D315 ベースを上回るものは無し。input-cond rank8 は dense D305 を
  -0.0106/-0.0109 改善したが D315 ベースには届かない。conv/learned-fb/row-norm はほぼ中立〜微悪。
  tanh/sym/skew/circulant は明確に悪化 (circulant は 1/3 params で大きく悪化)。

### 29b. scaling extras
- **D640 lr scaling (2k)**: lr1e-3 2.3699/2.2571, lr1.5e-3 2.3577/2.2403,
  **lr2e-3 2.3507/2.2337 (best)**, lr3e-3 2.3590/2.2532。D240-315 の lr3e-3 は D640 では最適でなく、
  scale 別 lr 調整が必要。
- **D640 token scaling**: 5k steps lr3e-3 **2.2232/2.1166** (2k 2.3590/2.2532 から -0.136/-0.137)。
  large D は 2k では未学習気味; 5k でもまだ改善中。
- **multi-seed**: D128 3seed mean **2.7814±0.0028 / 2.6943±0.0065**;
  D640 3seed mean **2.3582±0.0011 / 2.2524±0.0047** (seed ばらつきは小さく、topology 差より十分小さい)。
- **K2 extra inner step D315 (I=3)**: 2.4721/2.3581 (params 297,933 同一, MAC 388,395 で予算外)。
  同一 params なら I=2 の方が良い。
- **TF tuned schedule (L2 ff2d ctx64, 2k)**: cosine lr3e-3+EMA: d96 2.8813/2.8169,
  d192 2.6612/2.5789, d384 3.1279/3.0529 (lr 高すぎ); d384 lr1e-3 cosine+EMA は 2.5917/2.4983。
  TF は schedule/lr で大きく変わるが、それでも同 MAC では K2 が大幅に低い。

## Wave 30: 実行・長期・形成・データ診断
### 30a. KV-cache decode benchmark (`kv_decode_bench_v1.py`, `kv_decode_bench_v1.json`)
context64 = prompt32 + decode32, batch1, random weights。K2 D315 persistent mb kernel
(prefill T=32 reset=1, decode T=1 reset=0, 重みは decode 毎 launch で shared 再ロード) vs
TF d384 L2 ff1024 ctx64 eager + 検証済み手動 KV cache。
- 正しさ: ours prefill diff 6.0e-7, decode 5.8e-7; TF cached prefill 1.1e-4, decode 1.4e-4。
- ours prefill 0.884ms, 32 decode steps 1.979ms; TF prefill 1.855ms median/1.423ms min,
  32 decode steps 46.345ms median/36.798ms min。
- **pipeline total 14.46× median / 12.94× min; decode only 23.40× median / 18.59× min**。
  ※ random weights / TF eager KV cache / shared GPU noise の方向性 benchmark; full-forward batch1 seq64 の
  3× target とは別プロトコル。

### 30b. inference speed scaling (`inference_speed_scaling_v1.py`, JSON)
- context sweep (K2 D315 sb kernel vs TF d384 ctx=1024 eager, batch1 full forward):
  T=64..1024 で ours median 3.29/6.58/13.64/27.27/32.21ms, TF median 1.06/2.02/1.29/2.38/4.61ms;
  speedup median 0.32/0.31/0.09/0.09/0.14× (negative; 単一ブロック sb kernel は L2/latency 律速で
  TF の並列 GEMM に絶対速度で負ける。TF ctx1024 は pos テーブル増のため完全同条件ではない)。
- width sweep batch1 seq64: ours D128 0.409ms, D192 0.696, D315 1.504, D480 3.207, D640 5.638;
  TF d96 1.522, d192 2.048, d384 1.864 (noisy)。小 width では kernel が速いが大 width では TF に遅れる。

### 30c. long-stream no-reset eval (`streaming_eval_v1.py`, JSON)
16,384-token test stream, 256-token chunks 間で状態を持ち越し (resetなし) vs reset64:
- K2 10k: continuous **2.2942** vs reset64 2.3661 (**-0.0719**); state norm first/last/max 13.6/11.5/19.1
- K3 60k: continuous **2.1859** vs reset64 2.2568 (**-0.0709**); norm 10.3/8.1/17.6
→ 16k token 連続ストリームでも状態ドリフトなく -0.07 bpc の状態再利用が持続。

### 30d. formation / probing (`analyze_formation_v1.py`, JSON)
- K2 10k: W stable rank [18.1, 30.5] (D=315), W0-W1 cosine 0.013, gamma mean 1.33;
  state effective rank 16.8; ridge probe test acc: current token 0.954, previous 0.747,
  lag8 0.113 (majority 0.125), pos mod16 0.070 (.0625), pos mod64 0.024 (.0156)。
- K3 60k: W stable ranks [21.7,20.4,25.2], pairwise cosine 0.008-0.021, gamma mean1.24;
  state effrank17.8; current0.924, prev0.642, lag8 0.119, pos16 0.071。
→ 行列は互いにほぼ直交的に分化し低実効ランク構造を形成; 状態は現トークン・前トークンを強く線形保持するが
  raw lag8 や絶対位置は持たない。最終 checkpoint の snapshot 分析 (training dynamics ではない)。

### 30e. OOD code eval (`eval_ood_code_v1.py`, JSON)
repo 内 Python source bytes (1MB cap) を OOD として評価 (seq64 batch16 seed1234):
- K2 10k: enwik8 2.1237 → code **5.9917** (gap +3.8679)
- K3 60k: enwik8 2.0148 → code **6.2972** (gap +4.2825)
→ ドメインシフトで大幅悪化。コード/別ドメイン汎化は未達の課題。

### 30f. synthetic copy diagnostic (`run_synthetic_copy_v1.py`, JSON)
copy 32 symbols in seq64 (first32 random [0,32), next32 repeat), copy 区間の greedy accuracy:
- K2 D315 2k steps: **0.0329** (ほぼ 1/32=chance; loss ~3.46 nats = uniform over 32)
- TF d128 L2 ff256 2k steps: **1.000** (perfect)
- K2 10k steps 追試 (`synthetic_copy_v1_k2_10k.json`): **0.03125** (chance のまま, loss ~3.465, wall 135.5s)。
  ステップを 5 倍にしても copy を学習できない。TF は 1.000 のまま。
→ 固定 feedback の dense recurrence は attention が容易に解く in-context copy/induction を
  この学習予算では獲得できない (機構面の明確な弱点)。

## Wave 31: 固定窓 causal attention ハイブリッドが新ベスト + 機構/堅牢性/長期検証
すべて derived / NOT Original ARC。詳細は `WAVE31_REPORT.md`。

### 31a. hybrid fixed-window attention + dense recurrence (`hybrid_attn_step_lm_v1.py`)
32-d bottleneck embedding から rank16 の q/k/v を作り、固定窓 `window` の causal
attention context を input 射影の前に連結。KV は伸びず固定窓 (32 token x 32 dim)。
D=310, e_in=32, M=2, I=2: params **296,734** (0.09945×), MAC **288,752** (0.09791×;
窓32 定常最悪 289,000) で予算内。
| variant | val_bpc | test_bpc |
|---|---:|---:|
| dense D310 | 2.4757 | 2.3643 |
| hybrid w8 | 2.4665 | 2.3611 |
| hybrid w16 | 2.4559 | 2.3467 |
| **hybrid w32 (new best)** | **2.4490** | **2.3437** |
| hybrid w64 | 2.4565 | 2.3421 |
- **2k 3seed**: val 2.4490/2.4548/2.4526, test 2.3437/2.3408/2.3503 →
  **mean 2.4522 ± 0.0029 / 2.3449 ± 0.0049**。K2_M2_D315 3seed
  2.4582±0.0044/2.3563±0.0040 を **-0.0060 / -0.0114** 上回る。
- **10k seed0**: **2.2508 / 2.1482** (K2 10k 2.2597/2.1532 から -0.0089/-0.0050)。
- **context eval (10k, seq64学習)**: seq64 2.2774/2.1236, 128 2.2496/2.0743,
  256 2.1927/2.0969, 512 2.1634/2.0598, 1024 2.2205/2.0338。K2 10k より全長で良い。

### 31b. 合成機構診断 (`synthetic_tasks_v1_*`)
| task | model | acc (2k) |
|---|---|---:|
| copy32 | K2 | 0.0329 (10k でも 0.03125) |
| copy32 | hybrid_w32 | 0.1021 (部分改善だが未達) |
| copy32 | TF d128 | 1.000 |
| recall8 | K2 | 0.0698 (~chance 0.0625) |
| recall8 | hybrid_w32 | 0.2366 |
| recall8 | TF d128 | 0.3787 |
attention 追加で chance は超えるが copy/recall ゲートは未通過。機構面の課題は残る。

### 31c. TF lr/schedule sweep (2k, L2 ff2d ctx64)
d96 lr3e-3 cosine+EMA 2.8813/2.8169 (best), lr1e-3 3.2615/3.2188;
d192 lr3e-3 2.6612/2.5789 (best), lr1e-3 2.8728/2.7986;
d384 lr1e-3 2.5917/2.4983 (best), lr3e-4 2.9547/2.8900, lr3e-3 3.1279/3.0529。
TF は scale で最適 lr が大きく変わる。それでも best TF は同 MAC の ours に大差で劣る。

### 31d. 堅牢性・長期・メモリ・cross-episode
- **bf16/fp16 全モデル cast** (`quant_robustness_v1.json`): K2 10k fp32 2.2757,
  bf16 2.2755 (-0.0002), fp16 2.2757 (0.0000); K3 60k fp32 2.1724, bf16 2.1726 (+0.0002),
  fp16 2.1724 (0.0000)。weights fp32 1.19MB→bf16 0.60MB。
- **64k no-reset stream** (`long_stream_64k_v1.json`): K2 continuous 2.2102 vs reset64
  2.2856 (**-0.0755**); K3 60k 2.0961 vs 2.1738 (**-0.0777**)。
- **cross-episode state carry** (64 separated 128-token episodes, unrelated carry vs reset):
  K2 **+0.0431 bpc worse**, K3 **+0.0567 bpc worse** → cross-episode cumulative reuse
  の恩恵なし (むしろ汚染)。A7 は未達を示す負の証拠。
- **peak CUDA memory** (`memory_scaling_v1.json`, batch1 full forward): ours 26.49/26.69/
  26.95/27.48 MB at T=64/256/512/1024 (+0.99MB) vs TF ctx1024 27.22/31.59/46.34/96.68MB
  (+69.46MB) → 固定状態・固定窓のメモリ優位。
- 追記: forward の h/fb_vec 初期化 dtype を W.dtype に合わせ bf16/fp16 eval 可能化
  (fp32 の数値結果は不変)。

## 実行ファイル追記 (Wave 9-14) と失敗・途中停止の記録

### 新規スクリプト
| スクリプト | 内容 |
|---|---|
| `fast_graph_train_v1.py` | forward/backward/grad-clip/手書き Adam/step count を 1 CUDA graph 化。eager と数値一致 (~19x 高速)。`warmup`, `beta1`, `beta2`, `eps` を追加 |
| `dense_io_step_lm_v1.py` | full / input_full / head_full / both の I/O と bottleneck head, head_nonlin, input_nonlin, head_init_match |
| `multi_matrix_step_lm_v1.py` | 独立 dense transition W_0..W_{M-1} を inner step で巡回。bottleneck head (`e`), `head_nonlin`, `tie_io`, `residual` 対応 |
| `run_multi_matrix_sweep_v1.py`, `run_mm_diagonal_v1.py`, `run_mm_tuning_v1.py` | Wave 9/11 初期 sweep |
| `run_oneside_inner2_v1.py`, `run_both_inner2_v1.py`, `run_dense_variants_v1.py` | I/O bottleneck 系 sweep |
| `run_mm_lr_v2.py`, `run_mm_lr_v3.py`, `run_mm_lr_v4.py`, `run_mm_lr_v5.py`, `run_mm_opt_v1.py` | 高 LR front / LR floor / warmup / clip / beta / seed sweep |
| `run_mm_bottleneck_v1.py`, `run_mm_bottleneck_v2.py`, `run_mm_variants_v1.py` | bottleneck head + 高 LR/形状、variant sweep (variants_v1 は未実行のまま) |
| `run_mm_controls_v1.py`, `run_mm_confirm_v1.py` | アーキ対照 (K4/K2/swish/feedback2/residual/tie_io) と M2 3-seed + tied M1 対照 |
| `run_mm_long_v1.py` | K3_M3_D240 lr3e-3 の 5k/10k/20k/40k step 長 horizon (JSON 存在 config は skip 可能) |
| `inference_speed_mm_v1.py` | GPU 推論速度 (batch1 seq64, random weights, eager/graph) の方向性ベンチ |
| `fused_mm_inference_v1.py` | NVRTC + CUDA Driver API による単一block融合推論カーネル (K3_M3_D240) と速度測定 |
| `fused_mm_inference_v2.py` | 8-block/sequence global barrier 融合カーネル (batch1) と単一block版 |
| `run_mm_opt_v2.py`, `run_mm_ema_v1.py` | wd/EMA/feedback0/K4_M4/tie_io/EMA decay/seed/M2 の 2k 追試 |
| `run_mm_long_v2.py`, `run_mm_long_v3.py`, `run_mm_long_confirm_v1.py`, `run_mm_long_40k_ema.py` | 5k LR sweep、M2/M3 EMA 長 horizon、3-seed 5k、10k/40k EMA |
| `run_mm_emb_v1.py`, `run_mm_cycle_v1.py` | emb_scale sweep と continuous cycle 対照 |
| `run_mm_controls_v1.py`, `run_mm_confirm_v1.py` | lr3e-3 の K4/swish/feedback2/residual/tying 対照と seed/tied 対照 |

### 停止・途中終了 (JSON なし、結果として捏造しない)
- `dense_variants_v1` は 4 config で停止 (残り未実行)。
- `oneside_inner2_v1` は 6 config で停止 (残り headinitmatch/headnonlin_match 未実行)。
- `both_inner2_v1` は 3 config で停止 (headnonlin 等未実行)。
- `mm_bottleneck_v1` は 4 config 後に hnl を停止 (step1000 まで、JSON なし)。
- `mm_bottleneck_v2` は 3 config 後に D262_e47 を停止。
- `mm_lr_v3` は 6 config 後に K4 bottleneck D256_e64 を停止。
- `mm_lr_v4` は 3 config で停止 (D240 lr5e-3 が step500 CE 2.0444 の時点で停止)。
- `mm_lr_v5` は lr4e-3/lr6e-3 の 2 config 後に lr8e-3 start 直後に停止 (lr8e-3 JSON なし)。
- `mm_controls_v1` は 5 config 後に tie_io_D240 を停止 (step1000 CE 2.2659、JSON なし)。
- `run_mm_variants_v1.py` は作成のみで未実行。
- `mm_sweep_v1` は triple_inner5_D218 が eval 付近で `RuntimeError: CUDA error: an illegal memory access was encountered`、以降の 4 同時実行 config も同一プロセスで連鎖失敗し val=None JSON を保存 (捏造なし)。以降 2 並列以下を推奨。
- `params()` 初期バグ: gamma を二重計上し実 numel +D 過大だった。`multi_matrix_step_lm_v1.py` 修正済み。旧 JSON (mm_sweep/mm_tuning/mm_diagonal) の params は +D 過大だが全 config 予算内の結論は不変。新規スクリプトは `assert actual == m.params()` 済み。
- 既存記録: shifted-block v1 は step2000 で eval 前に停止 (JSON なし)、Kronecker/Monarch 初期 sweep は一部のみ、など。
