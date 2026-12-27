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