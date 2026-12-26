# origin main の目的・タスク・ローカル検証チェックリスト

確認日 2026-12-26。対象: `origin/main` = `d7d27d1`（fetch 確認済み、リモートブランチ `research/*` は参照しない）。
本ファイルは main の文書（`README.md`, `research/README.md`, `docs/roadmap.md`, `research/arc_lm/README.md`, `STEP_LOOP_ROADMAP.md`, `RESEARCH_LIST_VERIFICATION.md`, `FINDINGS_2026_12_22.md`）から目的と未完了タスクを抜き出し、ローカルで実際に検証した結果を記録する。

## 目的（origin/main の記述）

- ルート `README.md`: 単一の密行列 W・同期更新・一度きり入力・固定活性化・固定スカラー読み出しのみの ARC を固定し、学習と報酬設計で「固定された最小構造をどこまで伸ばせるか」を調べる。研究優先順位は (1) 報酬供給の自動最適化、(2) 制御されたパラメータ・入力・反復・タスク・計算予算下の経験的スケーリング。
- ルート `README.md` の未解決表: パラメータと教師数増加に対する全機能の頑健な獲得は未確立、学習済み密モデルでの因果的な機能回路再利用は未確立、ターゲット非依存の入力依存出力同定は Open、自然言語模倣は現状不十分、幅と獲得速度に一般的な計算効率則なし。
- 派生系列 `research/arc_lm/STEP_LOOP_ROADMAP.md`（Original ARC ではない）: 「安定した更新則で幅をスケールし、より大きなコーパスで評価してフロンティア規模の手法に到達する」ことが長期目標。現状はすべて小さなプロキシ。

## タスクリストとローカル検証結果

| # | タスク | 根拠 | 状態 | ローカル検証結果 / 次の一手 |
|---|---|---|---|---|
| V1 | 参照実装と仕様の整合、ユニットテスト | `arc/`, `tests/test_arc.py`, `docs/architecture.md` | **検証済み** | `python -m unittest discover -s tests` → 4/4 OK（2026-12-26、約0.03秒）。`python theory/check_scaling.py` → N=14..224 の FP64 最大誤差 4.4e-16〜3.1e-15。 |
| V2 | `origin/main` とローカルの同期確認 | git | **検証済み** | `git fetch origin main` 後、`origin/main` = `d7d27d1`。作業ツリーはローカル変更のみ（下記）。 |
| V3 | 既存の 20MB enwik8 step-LM 数値の JSON 照合 | `verify_new_results.py` | **検証済み（46/46）** | `python research/arc_lm/verify_new_results.py` → 46/46 PASS。w1024 1k/5k/10k/20k、w2048 5k/20k/40k、3seed 5k lr5e-4、新規 lr5e-4 単点、w448/w896 K=8 の行値、README 記載値を照合。 |
| V4 | 新規 lr 5e-4 結果の検証と文書化（単点） | `results/stepLM_enwik8_20m_*_lr0005_*.json` | **一部検証済み** | w2048 20k lr5e-4 seed0: val 2.1957 / test 2.0134 bpc（5k 2.2595/2.0858 から -0.064/-0.072、lr1e-3 20k 2.2869/2.1107 から -0.091/-0.097）。w1024 5k lr5e-4 seed0: val 2.3203 / test 2.1467、seed1: val 2.3229 / test 2.1510（s0 とほぼ一致）。両方 finite、params 15,534,796 / 6,720,204。README/FINDINGS に追記し検証済み。 |
| V5 | lr5e-4 の 3-seed 再現（w2048 20k、w1024 5k） | 実行中バックグラウンド | **実行中** | 22:50 時点で w1024 5k seed1 / w2048 20k seed1 が実行中。w1024 seed1 は完了（2.3229/2.1510）。残り w1024 seed2 と w2048 20k seed1/2 が実行中。完了後に集計 JSON を作り、V3 の検証を再実行する。 |
| V6 | lr5e-4 での学習量スケーリング（40k/80k） | `STEP_LOOP_ROADMAP.md`, `FINDINGS` | **未実施** | 20k lr5e-4 が 5k からまだ大きく改善しているため、次に w2048 40k lr5e-4 を回す価値が高い。 |
| V7 | 幅スケーリング > 2048（例 w4096） | `STEP_LOOP_ROADMAP.md` | **未実施** | lr5e-4 5k で w1024 2.3203/2.1467 < w2048 2.2595/2.0858（幅はまだ効く）。w4096 は未測定。GPU 空きメモリと時間を確認して設計。 |
| V8 | コーパス拡大（>20MB） | `STEP_LOOP_ROADMAP.md` | **未実施・データ制約** | ローカル `research/arc_lm/data/` は `tinyshakespeare.txt` 1,115,394 B、`enwik8.txt` 10,000,000 B、`enwik8_20m.txt` 20,000,000 B のみ。100MB enwik8 は未取得。 |
| V9 | 同一コーパスでのベースライン比較 | root README 未解決表 | **未実施** | 結果にある teacher は `teacher_d128.json`（tinyshakespeare、314,689 params、val 2.2339 / test 2.4931）と step-LM（20MB enwik8、別コーパス）のみで、20MB enwik8 上の Transformer/MLP ベースラインは無い。交絡した比較をしないこと。 |
| V10 | インターフェースのレバー（非線形デコーダ、最終状態外の読み出し、seq長、inner-step） | `STEP_LOOP_ROADMAP.md` 理論注記 | **未実施** | 線形ヘッドでの step ビット連結は `A+B r^T` に吸収される数学的 no-op（文書化済み）。非線形デコーダまたは最終状態外の読み出しが次の検証候補。lr5e-4 安定域での inner-step/seq 再探索も未実施。 |
| V11 | research list 01–10 のローカル証拠確認 | `RESEARCH_LIST_VERIFICATION.md` | **検証・文書ずれ修正** | 03: 幅ラダーの数値（w14 0, w28 0, w56 .750±.216, w64 .833±.072, w112 .500, w128 .708±.505, w224 1.000, w448 1.000, w896 1.000）を JSON から確認。w448/w896 K=8 seed0 の実測 1.000 が一覧末尾「未測定」と矛盾していたため research list を修正し README に追記。4: `summary_paired.csv` の n=20, gn_ok=20, adam_ok=2, gn_better=20, ratio median 6.016e-5 / 1.247e-4 を確認。5/6/7: item05/06/07 JSON の値（.8294/47.41/.485、6.7x/.2695/6.646、.6777→.5427）を確認。08: `h06_partial_sharing_v2/analysis.json` の PARTIAL_R2 ratio .80773、params 420 vs 616、wiring 62.18 vs 92.13、R1/R4/FULL NOT_SUPPORTED を確認。09: `r12_cumulative_circuit_reuse_v3/analysis.json` overall NOT_SUPPORTED を確認。01: `RESIDUAL_PILOT.md` は commit 746b164 に存在し現ツリーに無いことを確認。10: BLOCKED のまま。02 は文献・レポート参照のみで数値再計算は未実施。 |
| V12 | Original ARC の未解決課題（多点教師獲得、因果回路再利用、ターゲット非依存出力同定） | root README 未解決表 | **NOT_VERIFIED** | 現在の派生 step-LM 研究はこれらに答えていない。T0/T1 検討は別リモートブランチの未マージ研究であり main には入れていない。 |
| V13 | リポジトリ全体検証 | `ALL_WORK_VERIFICATION.json` | **記録確認** | 既存記録は pass=true, 658/658 checks（generated 2026-12-22）。今回再実行は未実施。 |

## 検証で見つかった不整合と対応

1. `research/arc_lm/RESEARCH_LIST_VERIFICATION.md` の item 03 は「w448 1.000」と書きつつ末尾に「Width 448/896 not measured」と矛盾していた。ローカル JSON `arc_world_v20_w448_K8_s0.json` と `arc_world_v20_w896_K8_s0.json` はどちらも exact/pixel 1.000（K=8、seed 0、5,000 updates、stored bits 512）を記録していたため、row 03 を修正し、`arc_world_v20.py` の結果メタデータ（`widths` と `limits`）が 16/32/64 固定の古い雛形だったのを実値に修正した。既存 JSON ヘッダの古い `widths`/`limits` は生データを書き換えず README に注記した。
2. `verify_new_results.py` の README 照合に lr5e-4 単点と w448/w896 の値を追加し、46/46 に拡張した。

## 現在のローカル変更（d7d27d1 以降）

- `research/arc_lm/README.md`, `FINDINGS_2026_12_22.md`, `RESEARCH_LIST_VERIFICATION.md`: lr5e-4 単点と w448/w896 の追記・修正。
- `research/arc_lm/verify_new_results.py`: 検証項目追加（46/46）。
- `research/arc_lm/arc_world_v20.py`: 結果メタデータの修正。
- `research/arc_lm/results/stepLM_enwik8_20m_w2048_in2_20k_lr0005_s0.json`, `..._w1024_in2_5k_lr0005_s0.json`: 完了済み新規結果。
- `research/arc_lm/MAIN_TASK_CHECKLIST.md`: 本ファイル。

## 再現コマンド

```sh
cd C:/Users/junny/ARC
git fetch origin main
python -m unittest discover -s tests -v
python theory/check_scaling.py
python research/arc_lm/verify_new_results.py
```
