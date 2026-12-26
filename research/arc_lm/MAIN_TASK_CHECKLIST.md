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
| V3 | 既存の 20MB enwik8 step-LM 数値の JSON 照合 | `verify_new_results.py` | **検証済み（105/105）** | `python research/arc_lm/verify_new_results.py` → 105/105 PASS。w1024 1k/5k/10k/20k、w2048 5k/20k/40k、3seed 5k lr5e-4（w1024・w2048）、3seed 20k lr5e-4 w2048、w4096 5k lr5e-4、tied 5k lr5e-4、100MB w1024 5k、TF baseline 5k/20k/d384 20k、equal-quality比、新規 lr5e-4 単点、w448/w896 K=8 の行値、README 記載値を照合。 |
| V4 | 新規 lr 5e-4 結果の検証と文書化 | `results/stepLM_enwik8_20m_*_lr0005_*.json` | **一部検証済み（52/52）** | w2048 20k lr5e-4 seed0: val 2.1957 / test 2.0134 bpc（5k 2.2595/2.0858 から -0.064/-0.072、lr1e-3 20k 2.2869/2.1107 から -0.091/-0.097）。w1024 5k lr5e-4 3-seed 完了: val 2.3199 +/- 0.0032 / test 2.1469 +/- 0.0040（s0 2.3203/2.1467, s1 2.3229/2.1510, s2 2.3165/2.1431）。w2048 5k lr5e-4 3-seed 2.2635/2.0935 から全seedで w2048 が優位（対応差 val -0.061/-0.056/-0.052、test -0.061/-0.047/-0.053）。README/FINDINGS 追記、verify 52/52。 |
| V5 | lr5e-4 の 3-seed 再現（w2048 20k、w1024 5k） | **完了・検証済み** | w1024 5k 3seed 検証済み（val 2.3199±.0032 / test 2.1469±.0040）。w2048 20k lr5e-4 3seed 完了: val **2.1942 ± .0025** / test **2.0127 ± .0021**（per-seed val 2.1957/2.1913/2.1955、test 2.0134/2.0103/2.0143）、全seed finite・非常に近い。lr1e-3のseed1/2発散と対照的に seed-robust。検証 58/58。 |
| V6 | lr5e-4 での学習量スケーリング（40k/80k） | `STEP_LOOP_ROADMAP.md`, `FINDINGS` | **未実施** | 20k lr5e-4 が 5k からまだ大きく改善しているため、次に w2048 40k lr5e-4 を回す価値が高い。 |
| V7 | 幅スケーリング > 2048（例 w4096） | `STEP_LOOP_ROADMAP.md` | **完了・検証済み（飽和）** | w4096 inner2 5k lr5e-4 seed0: params 39,455,436、val **2.2579** / test **2.0793**、wall 5,070s。w2048 seed0 2.2595/2.0858 から -0.0016/-0.0065 にとどまり、2.54倍のパラメータでほぼ改善なし→幅2048超は5kでは飽和。verify_new_results 63/63。 |
| V8 | コーパス拡大（>20MB） | `STEP_LOOP_ROADMAP.md` | **完了・検証済み（初回100MB）** | ローカル `research/arc_lm/data/` は tinyshakespeare 1,115,394 B、enwik8.txt 10MB、enwik8_20m.txt 20MB、enwik8_100m.txt 100,000,000 B（UTF-8 99,621,832文字・6064文字種）。`arc_step_lm_enwik8_100m.py` w1024 inner2 5k lr5e-4 seed0: params 13,481,904、val **2.2320** / test **2.1996**、wall 2,602s。語彙・テスト分割が20MBと異なるため cross-corpus bpc は交絡（20MB w1024 3seed 2.3199/2.1469）。verify_new_results 78/78。 |
| V9 | 同一コーパスでのベースライン比較 | root README 未解決表 | **初回ベースライン実行済み（限定）** | `tf_baseline_v1.py` 同一20MB enwik8: d768/L2/ff2048/ctx64・15,326,924 params、AdamW lr3e-4、5k steps、seed0 → val **2.2831** / test **2.1156** bpc、wall 617s。step-LM w2048 5k lr5e-4 seed0（15,534,796 params）は val 2.2595 / test 2.0858 で **-0.0236/-0.0298 良い**が wall 1,037s で遅い。1seed・Transformer lr未調整・別optimizerの初回比較であり、同等品質・速度優位の証明ではない（速度≥3xは未達）。**同TF 20k steps**: val 2.0728 / test 1.8933、wall 1,788s。step-LM w2048 20k lr5e-4 3seed（2.1942/2.0127、wall 4,610/5,212/5,501s）よりTFが約0.12bpc良く速い→step-LM優位は不支持。verify_new_results 82/82。 |
| V10 | インターフェースのレバー（非線形デコーダ、最終状態外の読み出し、seq長、inner-step） | `STEP_LOOP_ROADMAP.md` 理論注記 | **未実施** | 線形ヘッドでの step ビット連結は `A+B r^T` に吸収される数学的 no-op（文書化済み）。非線形デコーダまたは最終状態外の読み出しが次の検証候補。lr5e-4 安定域での inner-step/seq 再探索も未実施。 |
| V11 | research list 01–10 のローカル証拠確認 | `RESEARCH_LIST_VERIFICATION.md` | **検証・文書ずれ修正** | 03: 幅ラダーの数値（w14 0, w28 0, w56 .750±.216, w64 .833±.072, w112 .500, w128 .708±.505, w224 1.000, w448 1.000, w896 1.000）を JSON から確認。w448/w896 K=8 seed0 の実測 1.000 が一覧末尾「未測定」と矛盾していたため research list を修正し README に追記。4: `summary_paired.csv` の n=20, gn_ok=20, adam_ok=2, gn_better=20, ratio median 6.016e-5 / 1.247e-4 を確認。5/6/7: item05/06/07 JSON の値（.8294/47.41/.485、6.7x/.2695/6.646、.6777→.5427）を確認。08: `h06_partial_sharing_v2/analysis.json` の PARTIAL_R2 ratio .80773、params 420 vs 616、wiring 62.18 vs 92.13、R1/R4/FULL NOT_SUPPORTED を確認。09: `r12_cumulative_circuit_reuse_v3/analysis.json` overall NOT_SUPPORTED を確認。01: `RESIDUAL_PILOT.md` は commit 746b164 に存在し現ツリーに無いことを確認。10: BLOCKED のまま。02 は文献・レポート参照のみで数値再計算は未実施。 |
| V12 | Original ARC の未解決課題（多点教師獲得、因果回路再利用、ターゲット非依存出力同定） | root README 未解決表 | **NOT_VERIFIED** | 現在の派生 step-LM 研究はこれらに答えていない。T0/T1 検討は別リモートブランチの未マージ研究であり main には入れていない。 |
| V13 | リポジトリ全体検証 | `ALL_WORK_VERIFICATION.json` | **検証済み（658/658 PASS、再実行）** | `python research/adaptive_self_organization/src/verify_all_work.py` を再実行。初回は arc/core.py のハッシュ不一致で 521/658 FAIL（137 checks）。原因は以前の cleanup で arc/core.py を変更していたこと。frozen manifest 準拠の元の core.py（content SHA256 888561099e8b...、LF正規化）へ戻して再実行し **658/658 PASS** を確認（generated 2026-12-26T14:24:31Z）。参照テスト 4/4、verify_new_results 52/52 も再確認。 |

## 完全タスクインベントリ（main 文書の全項目）

初版の V1–V13 は step-loop LM と research list 中心で不足していた。main の全タスク文書を `main_task_audit.py` で機械抽出し、`MAIN_TASK_INVENTORY.md`（全項目の表）と `main_task_audit.json`（機械可読）に保存した。網羅件数は以下のとおり。

| 分類 | 根拠文書 | 件数 | 内容・主な状態（詳細は `MAIN_TASK_INVENTORY.md`） |
|---|---|---:|---|
| P01–P18 | `docs/research-purpose-ja.md` | 18 | 実現したい能力（一入力多出力、並列、共有、独立、部分共有、時間再利用、相互参照、合成、局所循環、IO帰還、IO配置、時間最適化、自律回路、累積獲得、資源効率、固定状態系列生成、構造簡素化、学習原理解析）。抽出完全性 18/18 確認。 |
| A01–A12 | `docs/research-purpose-ja.md` | 12 | 解明すべき数学的原理・学習技術（表現可能性、構造解析、寄与同定、効率的調整、干渉制御、自律回路形成、共有・独立配分、適応的IO、時間配置、状態発展制御、累積獲得、資源最適化）。抽出 12/12。A01–A05 に部分解析・小規模実証、A06–A12 の統合的達成は未確立と明記。 |
| PS01–PS08 | `research/parallel_superposition/PLAN.md` | 8 | 全結合の同時作用・交差作用・回路汎化の検証計画。**main 上のファイルは PLAN.md のみで未実施**（`files_on_main=["PLAN.md"]` を監査で確認）。 |
| H01–H16 | `HYPOTHESIS_LEDGER.md` | 16 | 仮説台帳。抽出台帳の状態: H01 PARTIAL、H02 PARTIAL、H03 NEGATIVE（単純時分割凍結）、H04 狭い代理支持、H05 NEGATIVE、H06 狭いwiring proxyのみ、H07 NEGATIVE、H08/H09 狭い転移、H10 NEGATIVE、H11 NEGATIVE、H12 NEGATIVE（凍結K1推論）、H13 算術のみ検証、H14 狭い代理支持、H15 最小パイロットのみ、H16 限定的v1混在。 |
| R01–R17 | `HYPOTHESIS_LEDGER.md` | 17 | 研究目標台帳。抽出 17/17。R14–R17 は NOT_VERIFIED、R12 は cumul reuse NOT_SUPPORTED、R13 は凍結K1推論 NEGATIVE、R15 は会計のみ等（全状態は `MAIN_TASK_INVENTORY.md`）。 |
| 最終性能目標 | `HYPOTHESIS_LEDGER.md` §3 | 6 | 同等品質 Transformer 比: パラメータ≤1/10、推論MAC≤1/10、実測推論速度≥3x、KVキャッシュなし、累積計算再利用、自律的形成。最初の3つは NOT_ACHIEVED/NOT_MEASURED、KVなしは構造可能・会計検証のみ、累積再利用・自律形成は NOT_VERIFIED。 |
| R1–R5 | `docs/roadmap.md` | 5 | 研究ロードマップ（R1 解析的証人と獲得難度、R2 報酬供給、R3 機能的合成と再利用、R4 入力情報と長出力スケーリング、R5 言語と同等品質効率）。抽出見出し 5/5 確認。 |
| Research list 01–10 | `research/arc_lm/RESEARCH_LIST_VERIFICATION.md` | 10 | 01 PARTIAL/費用FAIL、02 PARTIAL、03 PARTIAL、04 PARTIAL、05 NOT_VERIFIED、06 PARTIAL、07 NOT_VERIFIED、08 PARTIAL(negative)、09 PARTIAL、10 BLOCKED(hardware)。 |
| ルート README 証拠・未解決表 | `README.md` | 9 | 構成的算術、複数出力の限定実証、教師自動選択の探索実装、頑健獲得 未確立、因果回路再利用 未確立、入力依存出力同定 Open、言語模倣 不十分、幅・獲得速度の一般則なし、深さ・一次表現性の定理と学習保証なし。 |
| ARC-AOS フェーズ | `research/adaptive_self_organization/STATUS.json` | 5 | phase_3,4,5,6,7 は全て NOT_RUN。ledger は 3451 started/completed（cap: user-authorized none_user_authorized_2026_12_17）。`next_action` に per-order rank-one 介入、alpha sweep、追加seed、交差研究等の残課題。 |
| ALL_WORK_VERIFICATION | `.../reports/ALL_WORK_VERIFICATION.json` | 658 | 記録は pass=true 658/658（generated 2026-12-22）。ローカル再実行は未実施。 |

### 追加の検証タスク（V14–V20）

| # | タスク | 状態 | ローカル検証結果 |
|---|---|---|---|
| V14 | P01–P18 の全 18 目的を抽出し、main の現状記述と対応付ける | **検証済み（抽出）** | `main_task_audit.py` → 18/18 抽出、`docs/research-purpose-ja.md` line 97 の「A01–A05 部分、A06–A12 未確立」を確認。実装・達成状況は未検証項目を含む。 |
| V15 | A01–A12 の全 12 研究目的を抽出 | **検証済み（抽出）** | 12/12 抽出。 |
| V16 | PS01–PS08 が main に存在するか、実行済みか | **PS01のみ実行・PASS、PS02–08未実施** | PLAN.md に PS01–PS08 の 8 行を確認。**PS01 を zero-learning 実行（`ps01_check.py`, `PS01_RESULTS.md`）**: 中央区間恒等式が幅14/28/56で最大誤差 6.2e-16、方向微分 2.2e-10、11×11列挙誤差0、飽和領域では恒等式が1.55破れる（全中央割合.233）→PS01 PASS。PS02前提の教師候補実現可能性検算も完了（`ps02_feasibility.py`/`PS02_FEASIBILITY.md`: u²,v²,w²,uv,(u+v)²/2,u²+v² が t=2、u⁴ が t=4、幅14/28/56/112で最大誤差2.2e-16、全候補実現可能）。PS02の学習比較以降とPS03–PS08は未実施。 |
| V17 | H01–H16 / R01–R17 台帳の完全性と状態 | **検証済み（抽出）** | H 16/16（H01–H16）、R 17/17（R01–R17）抽出、各状態を `MAIN_TASK_INVENTORY.md` に保存。 |
| V18 | 最終性能目標 6 件の状態確認 | **検証済み（抽出）** | 6 件すべて抽出。パラメータ/MAC/速度の 1/10・3x は NOT_ACHIEVED/NOT_MEASURED、累積再利用・自律形成は NOT_VERIFIED。 |
| V19 | docs/roadmap R1–R5、ルート README 未解決表、research list の網羅 | **検証済み（抽出）** | roadmap 見出し 5/5、README 表 9 行、research list 10 行を確認。 |
| V20 | ARC-AOS 未実行フェーズと残課題の確認 | **検証済み（記録）** | phase_3–7 = NOT_RUN、ledger 3451/3451、next_action 記録あり。 |
| V21 | step-loop LM のパラメータ・MAC・状態メモリ会計 | **検証済み** | `step_lm_accounting.py` → vocab 2764、w1024 params 6,720,204・w2048 params 15,534,796 が記録 JSON と一致（PASS）。w2048 内訳: emb 5,660,672 + W 4,194,304 + c 16,384 + head 5,663,436、matmul 14,049,280 MAC/token、状態 2048 floats（KVキャッシュなし）。w4096 予測 39,455,436 params / 44,875,776 MAC/token。結果は `results/step_lm_accounting.json`。 |
| V22 | パラメータ効率レバー（embedding/head が w2048 の 73% を占める） | **実行済み・負の結果（タイイングで大幅悪化）** | `arc_step_lm_v1.py --tie`: params 15,534,796→9,874,124（-36.4%）。同条件 w2048 5k lr5e-4 seed0: val **2.9089** / test **2.7737** bpc（untied seed0 2.2595/2.0858 から +0.649/+0.688 の大幅悪化）。単純weight tyingはこのlr/予算では不支持（負の結果; 1seed・5k・長時間/lr調整未検証）。verify_new_results 68/68。 |
| V23 | 位相同期・多重循環記憶の理論検算（ユーザー提案） | **検証済み（9/9 PASS + 二重ループ疎構成）** | `theory_check.py` 9/9 PASS（中央恒等式・回転周期・非線形ARC回転埋め込み 3.5e-16・8位置リング1/4/8記憶＋同時平方≤5.6e-17・lcm 3x5/7x11/13x17全mn・交差項・FFT周波数混合・平方乗算）。さらに `two_loop_construction.py`（幅28、二つの4位置環が共通乗算器を共有）で位相同期・B±1位相ずらし・両方ずらしの出力が解析予測と誤差 ≤8.3e-17 で一致、共有出力遮断で全積0・復元で完全回復、B位相ずらしでも環A記憶不変（差0）を確認。 |
| V24 | 位相同期 4+4独立信号の自律学習 pilot（Original ARC） | **探索・事前登録確認ともPASS（確認20/20）** | `phase_comm_learning.py`（幅28/56/112、訓練2048テスト2048）。定数lr: 6000 w28 保持0/5・積0/5、w56 保持5/5(.0041)・積0/5(.0549); 12000 w56 保持5/5(.0022)・積0/5(.0434), w112 保持2/5・積0/5(.0335); 24000 w56 保持5/5(.0034)・積0/5(.0316)。**cosine lr (3e-3→3e-4, 12000更新) w56 探索5/5合格**（median max product .00175, recall .000564）。事前登録した新seed 8601–8620（20seed）確認は **20/20合格**（median max product .001716, range .001223–.003871; median max recall .000561, range .000433–.000854）。D条件（≤.01）達成。 |
| V25 | 位相介入（片側ずらし・共有遮断・復元・ランダム対照） | **暫定実施・負/不確定** | `phase_comm_interventions.py`（cosine w56探索5seed、h4介在）。感度上位4遮断: topA遮断は recall_A を全5seedで recall_B より大きく破壊（例 .0381 vs .0129）、topB遮断は recall_B を全5seedで recall_A より破壊（例 .076 vs .0169）→想起は部分的に分離。ただし積はどちら遮断でも大きく破壊（prod1 .19–1.79）しランダム遮断95%超は1/5seedのみ。h3/h5状態置換による位相±1模擬は予測シフト対応NMSE 1.25–2.70 がベース対応 .21–1.30 より悪く不支持。追加の軌道交換（`phase_comm_swap_intervention.py`: ドナーA/Bを1位相シフトし topA/topB 座標をh4で交換）も受取側 NMSE .12–.80 vs ドナー側 1.20–1.74 で内容転移せず不支持。D条件（.01/.05）未達、機構主張保留。 |
| V26 | 位相同期の幅スイープと非周期対照 | **検証済み（PASS/幅ゲート・非周期も5/5）** | cosine 12,000更新・seed8501–8505: w14 0/5（積 .776/保持1.006）、w28 0/5（.0327/.0236）、w56 5/5（.00175/.000564、確認20/20）、w112 5/5（.000959/.000238）→幅28→56に閾値。非周期スケジュール対照 `phase_comm_irregular.py`（7,10,12,14/17,18,20,22/19,21,23,25/26,28,30,32、w56 cosine）は5/5合格（積 .00345/保持 .00140）→振る舞いの成功は周期的位相同期を証明しない。 |
| V27 | 位相同期の対照タスク（squares/permuted/retention） | **検証済み（全て5/5）** | `phase_comm_controls.py`（幅56 cosine 12k、seed8501–8505）。squares（積をA_i²に置換）5/5（積 .00218/保持 .00082）、permuted（非巡回置換perm=(0,2,3,1)）5/5（.00383/.00094）、retention（想起のみ）5/5（保持 .0000855）→任意の時間・対応・自己演算でも学習成立するため、振る舞いの成功だけでは周期的位相同期を同定できない。明示的独立複製アーキテクチャ対照は未実装。 |
| V28 | 位相同期の自由発展スペクトル診断 | **検証済み（周期的集中なし＝負/不確定）** | `phase_comm_spectrum.py`（64step、batch512、seed8501–8505）。周期4/8ビンへの非DCパワー割合: cosine平均 .0446/.0328（一様 .0313近傍、最大 .066/.045）、constant .0281/.0278、irregular .0261/.0357、permuted .0546/.0469、squares .0274/.0214、retention .1065/.0423、untrained .0182/.0065。cosine学習モデルに強い周期4/8集中はなく、安定位相ループが自由発展を支配する証拠にならない。 |
| V29 | 固定読み出し位相多重化 vs 独立コピー対照 | **検証済み（多重化可・資源優位は不支持）** | `multiplex_readout_check.py`。8位置共有環（36非零重み）は8記憶の平方 [0,u7²,…,u1²] を固定読み出しで順次出力（誤差<1e-14）。8独立自己ループ対（32非零重み）は保持・平方とも誤差2.8e-17だが、時間不変固定読み出しでは定数しか出せず平方列不達成（最良静的残差 .0721）。共有環は独立対より重みが4多く、この課題での資源削減は示されない（利点は順次多重化の実現のみ）。 |
| V30 | 位相同期の学習独立コピー対照 | **検証済み（5/5合格、共有が約4倍安い）** | `phase_comm_independent_copies.py`（インデックス別4独立モデル×seed8501–8505、幅56 cosine 12k）。5/5seed合格（積 .000481–.001154 / 保持 .000063–.000141、共有確認と同等以上）。費用は params 12,544（共有3,136の4倍）、更新48,000（4倍）、学習時間約330s/seed（共有約76.5sの4.3倍）→共有モデル1個が約4倍安い。単一タスク族・5seed・幅56の限定。 |
| V31 | PS02 最小 pilot（単独 vs 同時学習）＋確認20seed | **探索・確認とも合格（限定）** | `ps02_pilot.py` / `PS02_PILOT_RESULTS.md`（幅28、u²@t2,v²@t4,w²@t6、固定割当、6000更新、定数lr）。探索seed8701–8703: joint 3/3（median active .00149）、single各3/3（.000141/.000411/.000098）だが他出力3.27–16.16。事前登録確認seed8801–8820: **joint 18/20合格**（median active .001726、all3同値）、**single_u2/v2/w2 各20/20**（.0000620/.000241/.000468、all3 9.58/2.96/2.49）。jointは1モデル784params/6000更新 vs 独立3モデル2352params/18000更新。幅スイープ（探索seed8701–8703）: 幅14 joint 3/3 median .000751、幅56 joint 3/3 median .001037（幅28は .00149）→全幅で合格・単調改善なし。確認は幅28のみ。他群 pilot（`ps02_groups.py`、幅28、seed8701–8703）: common（(u+v)²/2, uv, u²+v²）joint **2/3**（median active .009045、閾値付近; 単独各3/3）、heterogeneous（u²,uv,u⁴）joint **3/3**（median .007331; 単独各3/3）。これらは探索3seedのみ、確認・共有DNN対照は未実施。 |
| V32 | 最終性能目標に対するパラメータ/MAC/状態会計 | **検証済み（目標未達を定量確認）** | `inference_accounting.py`/`inference_accounting.json`: パラメータ一致Transformer d768/L2/ff2048/ctx64 = 15,326,924 params, 13,329,408 MAC/token, KV 196,608 floats@ctx64。step-LM w2048 = 15,534,796 params, 14,049,280 MAC/token, 状態2,048 floats（KVなし）。比 params 1.014・MAC 1.054（目標≤0.1は未達）、状態はTF KVの1/96（ctx64）。品質・実測速度は未検証。 |
| V33 | PS02 他群確認20seed・共有DNN対照 | **common PASS（20/20）、heterogeneous FAIL（11/20）、MLP 3/3** | `ps02_confirm20_groups_summary.json`（seed8901–8920）: common群 joint **20/20合格**（median max active .000826; single各20/20）、heterogeneous群 joint **11/20 FAIL**（median .007975; single_0/1 20/20、single_2(u⁴)18/20）。共有DNN対照 `ps02_mlp_control.py`（3-32-tanh-3 MLP, 227params, mac192, 全入力同時→3出力同時）は探索3/3合格（max NMSE .00908/.00963/.00977、閾値近傍）。MLPは制約の異なる派生アーキテクチャ対照。 |
| V34 | PS03 前提の介入法校正（zero-learning疎回路） | **検証済み（陽性検出・陰性非検出・出力遮断の非特異性）** | `ps03_detector_calibration.py`/`PS03_CALIBRATION.md`: 幅14疎回路で陽性・陰性A/B/Cの解析出力誤差5.55e-17。和/差摂動検出器は陽性のみ対(2,3)検出、陰性A/B/C検出0。出力座標遮断は陰性Cの無関係u/v出力も同時に0化→単一出力遮断では内部共有を同定不能。`ps03_calibration_pass=true`。学習モデルへの本適用とPS04–PS08は未実施。 |
| V35 | PS03 学習モデルへの介入検証 | **実施・負/不確定（限定）** | `PS03_LEARNED_MODEL_TESTS.md`（phase_comm cosine w56 5seed, h4介在）。topA遮断は recall_A を全seedで recall_B より破壊、topB遮断は逆（想起の部分分離）。積出力は topA/Bどちらの遮断でも大きく破壊され分散（prod1 .19–1.79; ランダム遮断95%超は1/5seed）。h3/h5置換による位相±1模擬は予測シフト対応NMSE1.25–2.70 > ベース.21–1.30で不支持。ドナー軌道交換も受取側.12–.80 vs ドナー1.20–1.74で転移せず。自由発展スペクトルも周期4/8集中なし。PS03学習モデルの共有回路同定は未確立。 |
| V36 | PS04 共有・独立形成の proxy 診断 | **探索実施（共通中間群の共有増は不支持）** | `ps04_sharing_pilot.py`/`PS04_SHARING_PILOT.md`（PS02 joint幅28・seed8701–8703、新規学習なし）。内部座標 outgoing column ゼロ化感度の上位4座標overlap: independent 2.33/2.67/2.00（Jaccard .422/.511/.359）、common 1.67/2.33/2.00（.295/.422/.359）、heterogeneous 1.67/2.67/2.67（.270/.511/.511）。共通中間群が独立群より多く共有する証拠なし。単一座標proxy・3seed・単一タスク族の限定。確認20seed（`ps04_sharing_confirm.py`/`PS04_SHARING_CONFIRM.json`; independent 8801–8820, common/hetero 8901–8920）: Jaccard独立 .544/.497/.564、common .266/.473/.368、hetero .345/.604/.438（共有top座標平均3.70/3.50/3.55）→ commonは全ペアでindependentより低く、負のproxy結果を確認。 |
| V37 | PS05 学習済みjointモデルの汎化 pilot（zero-learning） | **一部検証（外挿は0/3失敗）** | `ps05_generalization_pilot.py`/`PS05_GENERALIZATION_PILOT.md`（PS02 joint幅28・seed8701–8703、入力U[-0.5,0.5]学習）。fresh same-range 3/3（median max .00150）、scaled 0.8 3/3（.000766）、correlated v=-u 3/3（.00242）、sign-negated 3/3（.00157）、corner grid 2/3（median .00591; seed8703 .0173失敗）、**extrapolate U[-0.6,0.6] 0/3（median .0211、範囲外で失敗）**。前段変換課題・同時別計算・他群/幅は未実施。 |
| V38 | PS08 既存PS02学習の資源・品質会計 | **探索集計済み（限定）** | `ps08_resource_pilot.py`/`PS08_RESOURCE_PILOT.md`（新規計算なし）。independent joint: 幅14 3/3 median .000751・params196・MAC/ex1,568・wall11.9s; 幅28 3/3 .00149・784・6,272・12.0s; 幅56 3/3 .001037・3,136・25,088・12.4s。common幅28 2/3 .009045、heterogeneous幅28 3/3 .007331。合格条件の最小資源は幅14（196 params, 1,568 MAC）。品質は幅に対し非単調で一般的スケーリング則ではない。PS06–PS07は未実施。 |
| V39 | PS06 逐次獲得と保持 pilot（replay/joint対照） | **探索実施（replay/joint保持3/3、no-replay忘却）** | `ps06_cumulative_pilot.py`/`PS06_RESULTS.md`（幅28、A=u²@t2→B=v²@t4、各3000更新計6000、seed8701–8703）。no_replay: pass_both 0/3（A中央値 .278忘却、B 3/3）、reverse: 0/3（B 1.335忘却、A 3/3）。replay: **3/3**（A .000141/B .000348）、joint: **3/3**（.000261/.000202）。GN変種・30%費用基準・20seed確認・累積費用比較は未実施。PS07は未実施。 |
| V40 | PS07 凍結W IO選択 vs 固定IO pilot | **探索実施（固定IOと同一・改善なし）** | `ps07_io_selection_pilot.py`/`PS07_IO_SELECTION_PILOT.md`（PS02 joint 3seed、val512選択/test2048評価、W凍結）。固定IO(pair12,13,t=2/4/6): test max NMSE central .001493（per-seed max .001135/.001493/.003324）。時刻選択(24候補)も座標対+時刻選択(9,072候補)も全seedで固定(12,13;2,4,6)を選択し、test max NMSE .001493で改善なし。選択費用を払っても改善せず固定IO同等→動的IO必要性は不支持（限定：独立群・幅28・凍結W・読み出し選択のみ）。 |
| V41 | 実測推論速度の予備ベンチマーク | **予備測定（速度目標に反する方向）** | `inference_speed_bench.py`/`results/inference_speed_bench.json`（CPU 1thread, batch1, seq64, 5iters, ランダム初期重み）。step-LM w2048 0.3778 s/batch（5.903 ms/token）vs TF d768/L2 0.0576 s/batch（0.899 ms/token）→TFが6.56倍速い。学習済み・GPU・同等品質の速度比較は未実施; speed≥3x目標には現状反する。 |
| V42 | PS05 拡張（入力変換・同時別計算・未学習象限） | **一部検証（干渉・合成に失敗）** | `ps05_extra_pilot.py`/`PS05_EXTRA_PILOT.md`（PS02 joint幅28・3seed、zero-learning）。positive_quadrant 3/3（.00125）、mixed_sign 3/3（.00297）、translated_shift_target_shifted 3/3（.00105）。**translated input→original target（オフセット補正）0/3（median .409）**、**未使用座標5,6に別信号 concurrent 0/3（.522, max .846）**、**未使用座標3..6 concurrent 0/3（.479, max .571）**。学習入力分布への強い依存、同時別計算は不支持。 |
| V43 | 累積再利用 pilot（A事前学習→B獲得費用・A保持） | **探索実施・累積再利用は不支持** | `ps06_reuse_cost_pilot.py`/`PS06_REUSE_COST.md`（幅28、A=u²@t2,B=v²@t4、seed8701–8703、B更新1500）。scratch_B: B 3/3合格 median .000311、A pass0/3（3.268）。pretrainA_then_B（A3000→B1500）: B 3/3 median .000181（42%低下）だが両条件ともBは合格済みで閾値更新数削減は未確認、Aは0/3忘却（.230）。旧機能保持+新規獲得費用削減の累積再利用は未確立。 |
| V44 | equal-quality 比較: 小型TF d384 vs step-LM | **検証済み（最終目標は全方向未達）** | `equal_quality_accounting.py`/`results/equal_quality_d384_vs_steplm.json`。TF d384/L2/ff1024/ctx64 20k: params **4,912,332**、MAC/token **3,912,192**、val **2.1693**/test **1.9954**、wall 680s。step-LM w2048 20k lr5e-4 3seed（params15,534,796、MAC/token14,049,280、val2.1942/test2.0127、wall4610–5501s）よりTFが良く速い。step-LM/TF比: **params 3.162x、MAC 3.591x（≤0.1x目標に反し3倍超の過剰）、wall約7.5x遅い**→パラメータ/MAC/速度目標は全方向未達。verify 89/89。 |
| V45 | PS06 検証ゲート到達更新数（累積費用） | **探索実施（事前学習込み総費用は増加＝累積再利用不支持）** | `ps06_cost_to_gate.py`/`PS06_COST_TO_GATE.md`（幅28、A=u²@t2,B=v²@t4、seed8701–8703、val512で両NMSE≤.01ゲート、250更新毎）。joint（A+B同時）は全seed **750更新**でゲート、停止時テスト3/3合格。preA1k_replayは総1250更新、preA3k_replayは総3250更新で、事前学習込み総費用は増加。replay保持は支持されるが累積費用削減は不支持。 |
| V46 | 学習済みARC vs 共有MLPの実測CPU推論時間 | **測定済み（ARCが3.1–13.2x遅い）** | `ps02_speed_bench.py`/`PS02_SPEED_BENCH.md`（numpy1thread, batch2048, 3seed, 5回中央値）。MLP 3.43 ms（params227, MAC192, NMSE.00963, 3/3合格）vs ARC w14 10.73 ms（3.13x遅, .000751）、w28 23.66 ms（6.90x遅, .00149）、w56 45.41 ms（13.24x遅, .00104）、全ARC 3/3合格。MLPは同時入出力の派生上界対照。ARCの速度優位は不支持。 |
| V47 | PS03 改良介入: 分散部分空間の交換・位相シフト | **実施・負/不確定** | `phase_comm_subspace_intervention.py`/`PS03_SUBSPACE_INTERVENTION.md`（cosine w56 5seed、h4のridge probe上位4次元部分空間）。probe特異値1.31–1.93でA/B情報は線形に存在。A部分空間をドナーAへ交換: 受取目的0.568–1.374 vs ドナー0.803–1.424でクリーンな転移なし。B交換も受取.879–1.206 vs ドナー.892–1.501で混在。A部分空間をh5へ置換（位相模擬）: 受取.526–1.546、予測シフト対応1.393–2.248で不支持。ランダムrank4交換平均.149–.227より破壊大だが転移せず。機構同定は未確立。 |
| V48 | 異周期3×5ループの全組合せ生成 疎構成 | **検証済み（解析構成）** | `lcm_ring_construction.py`/`lcm_ring_results.json`。幅28・56非零重みで周期3環Aと周期5環Bが共通乗算器・固定読み出しを共有: 出力は u[-s mod3]*v[-s mod5] に一致（最大誤差4.16e-17）、15ステップで全15組合せが一度ずつ出現、B位相+1シフトも予測一致（4.16e-17）、読み出し遮断で全0、最大事前活性.3195≤.5。解析的疎構成（診断専用）であり学習形成・演算量優位は未検証。 |
| V49 | w2048 40k lr5e-4 seed0 の完了・統合 | **完了・検証済み（equal-qualityでも効率目標未達）** | w2048 40k lr5e-4 s0: val **2.1649** / test **1.9827**、wall 11,487s。20k lr5e-4 s0（2.1957/2.0134）から -0.0309/-0.0307、40k lr1e-3 s0（2.2672/2.1012）から -0.1023/-0.1185。TF d384 20k（2.1693/1.9954）よりbpcは僅かに良い（-0.0044/-0.0127）が params3.162x・MAC3.591x・wall16.88x遅い。TF d768 20k（2.0728/1.8933）より悪い。TF d384 20k 3seed aggregate: val 2.1662±.0086 / test 1.9873±.0097（walls 680/365/366s mean470.5s）。40k step-LMはTF3seed平均よりval -0.0013/test -0.0046僅かに良いがparams3.16x・MAC3.59x・wall24.4x（11487s vs 470.5s）。verify 98/98。 |
| V50 | バイトレベル(vocab256) step-loop LM 効率改善 | **w2048完了・w1024/TFbytes実行中** | `arc_step_lm_bytes_v1.py`（raw bytes vocab256; bpc=bits/byte）。**w2048 5k lr5e-4 s0 完了**: params 5,259,520（char比 -66.1%）、MAC/token 8,912,896（-36.6%）、val **2.2521** / test **2.1168** bpb、wall1,118s。w1024（params1,581,312/MAC2,359,296）と同語彙TFbytes（d384/L2/ff1024/ctx64 20k）は実行中。verify_new_results 105/105。 |

## 検証で見つかった不整合と対応

1. `research/arc_lm/RESEARCH_LIST_VERIFICATION.md` の item 03 は「w448 1.000」と書きつつ末尾に「Width 448/896 not measured」と矛盾していた。ローカル JSON `arc_world_v20_w448_K8_s0.json` と `arc_world_v20_w896_K8_s0.json` はどちらも exact/pixel 1.000（K=8、seed 0、5,000 updates、stored bits 512）を記録していたため、row 03 を修正し、`arc_world_v20.py` の結果メタデータ（`widths` と `limits`）が 16/32/64 固定の古い雛形だったのを実値に修正した。既存 JSON ヘッダの古い `widths`/`limits` は生データを書き換えず README に注記した。
2. `verify_new_results.py` の README 照合に lr5e-4 単点と w448/w896 の値を追加し、52/52 に拡張した。
3. リポジトリ全体検証の再実行で、以前の cleanup により変更された `arc/core.py` が 137 個の frozen manifest 検査に抵触していた（521/658 FAIL、`arc_core_unchanged` 等）。`arc/core.py` を f101245 の manifest 準拠版へ戻し、再実行で **658/658 PASS** を確認した。dtype/activation の簡略化は取り消し、core.py は凍結仕様のまま保持する。reward.py と tests の整理は全体検証・参照テストに影響なし。

## 現在のローカル変更（d7d27d1 以降）

- `research/arc_lm/README.md`, `FINDINGS_2026_12_22.md`, `RESEARCH_LIST_VERIFICATION.md`: lr5e-4 単点と w448/w896 の追記・修正。
- `research/arc_lm/verify_new_results.py`: 検証項目追加（46/46）。
- `research/arc_lm/arc_world_v20.py`: 結果メタデータの修正。
- `research/arc_lm/results/stepLM_enwik8_20m_w2048_in2_20k_lr0005_s0.json`, `..._w1024_in2_5k_lr0005_s0/s1/s2.json` + `..._w1024_in2_5k_lr0005_3seed_aggregate.json`: 完了済み新規結果。
- `research/arc_lm/MAIN_TASK_CHECKLIST.md`: 本ファイル（V1–V20 + 完全インベントリ）。
- `research/arc_lm/main_task_audit.py`, `main_task_audit.json`: main 全タスク文書の機械監査（P/A/PS/H/R/目標/roadmap/research list/AOS phase/status）。
- `research/arc_lm/gen_task_inventory.py`, `MAIN_TASK_INVENTORY.md`: 監査結果の全項目表。

## 再現コマンド

```sh
cd C:/Users/junny/ARC
git fetch origin main
python -m unittest discover -s tests -v
python theory/check_scaling.py
python research/arc_lm/verify_new_results.py
```
