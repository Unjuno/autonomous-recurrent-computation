# Train-Then-Compress 実験計画（詳細版）

作成: 2026-12-28。Phase 1 (40k cosine teachers) 完了後に実行する実験の詳細計画。

## 0. 現在の到達点（Phase 1 完了後）

| 指標 | w1024 cos 20k | w2048 cos 20k | TF bytes 20k |
|---|---|---|---|
| val bpc | 2.0888 | 2.0105 | 2.1419 |
| test bpc | 1.9343 | 1.8601 | 1.9978 |
| params | 1.58M | 5.26M | 2.98M |
| MAC/token | 2.36M | 8.91M | 2.95M |
| wall (20k) | 5,351.5s | 5,444.8s | 535.7s |

## 1. Phase 2: 蒸留（Knowledge Distillation）

### 1-1: w2048 → w512 蒸留

**仮説**: w2048 cosine 40k の知識を w512 に転移すれば、w512 の品質が TF bytes 20k に接近する

**設定**:
- Teacher: w2048 cosine 40k checkpoint
- Student: w512 (params 528,640, 0.177x TF)
- 手法: soft KD (T=2.0, alpha=0.5) + CE + cosine lr
- ステップ: 20,000
- 期待: student val bpc < 2.10 (teacher 2.01 の 95%)

**成功基準**: student が TF bytes 20k (2.1419) を上回る

### 1-2: w2048 → w320 蒸留

**仮説**: w2048 の知識を w320 に転移すれば、params 0.090x で TF bytes に接近する

**設定**:
- Teacher: w2048 cosine 40k checkpoint
- Student: w320 (params 269,056, 0.090x TF)
- 手法: soft KD (T=2.0, alpha=0.5) + CE + cosine lr
- ステップ: 20,000
- 期待: student val bpc < 2.20

**成功基準**: student が TF bytes 5k (2.3798) を上回る（0.1x params で 5k TF 品質を超える）

### 1-3: w1024 → w320 蒸留

**仮説**: w1024 cosine 20k の知識を w320 に転移すれば、0.530x → 0.090x の転移が可能

**設定**:
- Teacher: w1024 cosine 20k checkpoint
- Student: w320
- 手法: soft KD (T=2.0, alpha=0.5) + CE + cosine lr
- ステップ: 20,000

---

## 2. Phase 3: 刈り取り・量子化

### 3-1: Magnitude Pruning 50% + Fine-tune

**仮説**: W の 50% を刈り取っても、fine-tune で品質を回復できる

**設定**:
- 対象: w2048 cosine 40k checkpoint
- 手法: magnitude pruning (W のみ) + CE fine-tune 5k steps
- 期待: nonzero params 50% 削減、品質劣化 < 0.05 bpc

### 3-2: fp16 量子化

**仮説**: fp32→fp16 で速度 2x、品質劣化 < 0.01 bpc

**設定**:
- 対象: w2048 cosine 40k checkpoint
- 手法: model.half() + fp16 inference
- 測定: bpc, wall time, メモリ

### 3-3: int8 動的量子化

**仮説**: fp32→int8 で速度 4x、品質劣化 < 0.05 bpc

**設定**:
- 対象: w2048 cosine 40k checkpoint
- 手法: torch.quantization.quantize_dynamic
- 測定: bpc, wall time, メモリ

---

## 3. Phase 1: 機構発見

### 1-1: Activation Patching

**仮説**: 学習済み W の各要素を介入し、出力への因果的影響を測定すれば、共有計算回路を同定できる

**設定**:
- 対象: w1024 cosine 20k checkpoint
- 手法: 各 W[i,j] をゼロ化 → 出力誤差の変化を測定
- 評価: 影響マップ、top-k 重要な要素、出力間の overlap

### 1-2: Circuit Identification

**仮説**: activation patching の結果から、共有計算回路を同定できる

**設定**:
- 対象: activation patching の結果
- 手法: 影響の大きい要素のクラスタリング、回路の同定
- 評価: 回路の共有率、 params/MAC 削減の可能性

---

## 4. 実行順序

```
Phase 1 (40k teachers) → 完了待ち
  ↓
Phase 2 (distillation) → w2048→w512, w2048→w320, w1024→w320
  ↓
Phase 3 (pruning + quantization) → 50% pruning, fp16, int8
  ↓
Phase 1 mechanism discovery (activation patching) → 回路の同定
  ↓
Phase 4 (speed benchmark) → 学習済みモデルでの実測
```

## 5. 検証基準

- `verify_new_results.py` に新結果を追加
- `verify_all_work.py` で 658+ checks PASS
- 参照テスト 4/4 OK
- 全 commit/push

## 6. リスクと撤退条件

- 蒸留が失敗（student が teacher 品質に接近しない）→ 刈り取り単独では params 0.1x は困難。学習可能活性化（KAN）を検討
- 量子化で品質崩壊（>0.1 bpc 劣化）→ mixed precision を検討
- 速度が 3x に届かない → アーキテクチャ変更を検討。Original ARC 制約とのトレードオフを明示