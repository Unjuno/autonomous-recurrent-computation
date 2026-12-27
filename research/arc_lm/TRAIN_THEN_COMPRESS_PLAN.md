# 研究計画: Train-Then-Compress（学習は大きく、推論は刈り取る）

作成: 2026-12-27。目的は最終性能目標（params≤1/10, MAC≤1/10, 速度≥3x, KVキャッシュなし, 累積再利用, 自律形成）を達成するための実験計画を定義する。

## 0. 現状の到達点（ベースライン）

| 指標 | 最良値 | 参照 (TF bytes d384 20k) |
|---|---|---|
| val bpc | 2.0105 (w2048 cosine 20k) / 2.0888 (w1024 cosine 20k) | 2.1419 |
| test bpc | 1.8601 / 1.9343 | 1.9978 |
| params | 5.26M / 1.58M | 2.98M |
| MAC/token | 8.91M / 2.36M | 2.95M |
| wall (20k) | 5,444.8s / 5,351.5s | 535.7s |
| params比 | 1.763x / 0.530x | 1.0x |
| MAC比 | 3.022x / 0.800x | 1.0x |
| 速度比 | 10.16x / 9.99x 遅い | 1.0x |

品質は TF を上回るが、params/MAC/速度の 1/10 目標には遠い。

## 1. 仮説

### H-A: 学習容量と推論効率は分離できる
- 大きなモデルで学習し、蒸留/刈り取り/量子化で小さなモデルに転移すれば、params/MAC ≤0.1x と品質を両立できる
- 根拠: w1024 cosine 20k は 0.530x params / 0.800x MAC で TF を上回る品質を達成。さらに蒸留で w320/w256 に転移できる可能性

### H-B: 量子化で速度目標に近づける
- fp32→int8 で 2-4x の速度改善が期待できる
- 現状 GPU で 21.84x/19.66x 遅い → int8 で 5-10x に改善すれば、3x 目標に近づく
- 根拠: 逐次処理のオーバーヘッドが支配的だが、量子化で matmul が高速化

### H-C: 学習可能活性化で狭幅の品質を改善
- 固定 GELU では幅≤325 で品質が急落する
- KAN/spline（H01/H02）を導入すれば、狭幅でも TF 等品質に接近できる可能性

### H-D: 内部ステップ数の削減
- inner=2 → inner=1 で MAC 半減・wall 2.5x 改善（品質微減 +0.0159/+0.0111）
- inner=1 + 量子化 + TorchScript で速度目標に近づける可能性

---

## 2. 実験計画

### Phase 1: 教師モデルの品質上限（GPU, ~3.2h/ジョブ）

| 実験 | コマンド | 目的 |
|---|---|---|
| E1-1 | w2048 cosine 40k (`--width 2048 --steps 40000 --lr 0.0005 --lr-min 0.000025 --save`) | 品質の上限を取る。20k→40k でさらに改善するか |
| E1-2 | w1024 cosine 40k (`--width 1024 --steps 40000`) | w1024 の品質上限 |

**成功基準**: val bpc < 2.0 (w2048) / < 2.05 (w1024)
**保存**: `--save` で checkpoint を `checkpoints/` に保存（蒸留の教師に使用）

### Phase 2: 蒸留（Knowledge Distillation）（GPU, ~1.1h/ジョブ）

| 実験 | 教師 | 生徒 | 目的 |
|---|---|---|---|
| E2-1 | w2048 cosine 40k | w512 cosine 20k | params 0.177x で TF 品質に接近 |
| E2-2 | w2048 cosine 40k | w320 cosine 20k | params 0.090x で TF 品質に接近 |
| E2-3 | w1024 cosine 20k | w320 cosine 20k | 0.530x → 0.090x の転移 |

**成功基準**: student val bpc が teacher の 95% 以内（w512: <2.10, w320: <2.20）
**手法**: soft target KD (temperature 2.0, alpha 0.5) + CE

### Phase 3: 刈り取り・量子化（CPU/GPU, ~1h）

| 実験 | 手法 | 目的 |
|---|---|---|
| E3-1 | Magnitude pruning 50% + fine-tune 5k | params/MAC 50% 削減、品質維持 |
| E3-2 | fp16 量子化 | 速度 2x、メモリ 2x |
| E3-3 | int8 量子化 | 速度 4x、メモリ 4x |
| E3-4 | E3-1 + E3-3 組み合わせ | params 0.05x + 速度 4x |

**成功基準**: 品質劣化 < 0.05 bpc、速度改善 ≥2x

### Phase 4: 速度ベンチマーク（GPU, ~30min）

| 実験 | 内容 |
|---|---|
| E4-1 | 学習済みモデルでの推論速度実測（batch1/batch32, seq64, GPU） |
| E4-2 | inner=1 + 量子化 + JIT の組み合わせ速度 |
| E4-3 | KV-cache 付き TF との公平な decode 比較 |

---

## 3. 実装が必要な変更

1. **checkpoint 保存**: `arc_step_lm_bytes_v1.py` / `arc_step_lm_bytes_cosine_v1.py` に `--save` オプション追加
2. **蒸留ランナー**: `arc_step_lm_bytes_distill_v1.py`（teacher checkpoint を読み込み、soft KD で student を学習）
3. **刈り取りスクリプト**: `prune_step_lm.py`（magnitude/structured pruning + fine-tune）
4. **量子化ベンチ**: `quantize_bench.py`（fp16/int8 の速度・品質測定）

---

## 4. 検証基準

- `verify_new_results.py` に新結果を追加（bpc, params, MAC, wall, ratios）
- `verify_all_work.py` で 658+ checks PASS
- 参照テスト 4/4 OK
- 全 commit/push

---

## 5. 想定タイムライン

| Phase | 所要時間 | GPU |
|---|---|---|
| Phase 1（教師 40k ×2） | ~6.4h | 2ジョブ並列 |
| Phase 2（蒸留 20k ×3） | ~3.3h | 3ジョブ並列 |
| Phase 3（刈り取り+量子化） | ~2h | CPU/GPU |
| Phase 4（速度ベンチ） | ~30min | GPU |
| **合計** | **~12h** | |

---

## 6. リスクと撤退条件

- **蒸留が失敗**（student が teacher 品質に接近しない）→刈り取り単独では params 0.1x は困難。学習可能活性化（KAN）を検討
- **量子化で品質崩壊**（>0.1 bpc 劣化）→ mixed precision（fp16 W + int8 activation）を検討
- **速度が 3x に届かない**→ アーキテクチャ変更（逐次処理の並列化）を検討。Original ARC 制約とのトレードオフを明示

---

## 7. 現在のベースライン（再掲）

| 指標 | w1024 cosine 20k | w2048 cosine 20k | TF bytes 20k |
|---|---|---|---|
| val bpc | 2.0888 | 2.0105 | 2.1419 |
| test bpc | 1.9343 | 1.8601 | 1.9978 |
| params | 1.58M | 5.26M | 2.98M |
| MAC/token | 2.36M | 8.91M | 2.95M |
| wall (20k) | 5,351.5s | 5,444.8s | 535.7s |

品質は TF を上回るが、params/MAC/速度の 1/10 目標には遠い。蒸留・刈り取り・量子化で bridge する。