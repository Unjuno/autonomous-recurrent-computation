# PS03 20seed確認: cosine位相同期モデルでの因果介入（seeds 8601–8620）

2026-12-27 実施。`phase_comm_interventions_confirm.py` → `phase_comm_interventions_confirm_results.json`。事前登録20seedの cosine lr 12,000更新 幅56 位相同期確認モデル（`phase_comm_confirm_cos_weights.npz`; 学習20/20 PASS）に対し、探索5seed（8501–8505）と同じ介入プロトコル（T0=4、テスト先頭256、単一座標delta=0.02感度、上位4座標遮断、同サイズランダム遮断100回、隣接時刻h3/h5置換、シフト標的比較）を適用。

## 結果（20seed集計）

- ベースNMSE中央値: prod1 **.001045**, prod2 **.001485**, recall_A **.000442**, recall_B **.000470**。
- **想起の方向的分離は部分的**: topA遮断で recall_A > recall_B は **15/20**、topB遮断で recall_B > recall_A は **14/20**（探索5seedでは5/5）。全seedでは成立せず単一座標top4近似の限界。
- **積出力の遮断破壊**: topA遮断の積合計中央値 **.814**、topB **.615** で大きく悪化するが、同サイズランダム遮断p95中央値 **1.537** を上回るseedは **A 1/20、B 1/20** のみ（探索では合計1/5）。積は広く分散し特定座標に帰属できない。
- **位相シフト置換は不支持**: 予測シフト対応の方向条件 `A_adv_to_shift+1 < A_adv_to_base` は **0/20**、`B_adv_to_shift+1 < B_adv_to_base` も **0/20**。中央値は A_adv_to_base .411 / A_adv_to_shift+1 **1.671**、A_adv_to_shift-1 **1.763**、B_adv_to_base .303 / B_adv_to_shift+1 **1.452**、B_adv_to_shift-1 **1.530**。置換は常に予測シフトより大きく悪化。

## 判定と限界

- 20seedでも **座標遮断・近傍時刻置換による位相同期の機構同定は不支持**。想起の部分的遮断差は単一座標top4 proxyの範囲で15/14 of 20にとどまり、積はランダム遮断と区別できない。
- 単一T0=4・単一座標感度上位4・batch256・幅56 cosineモデルの限定。分散部分空間介入の20seed確認は別途実施済み（下記）。
- 追加: topA/topB/topP上位4座標の重なりは平均交差 .30/.30/.35（Jaccard .045–.05、非重複15/20以上）で偶然期待（4×4/56=.286）と同程度。shared座標への感度帰属は見られない。

## スペクトル20seed確認（`phase_comm_spectrum_confirm.py` → `phase_comm_spectrum_confirm_results.json`）

事前登録cosine確認20seed（8601–8620）の自由発展（T=64, batch512, 非DCビン=32本なので一様割合 .03125）:

| モデル | mean period4(bin16) | mean period8(bin8) | max p4 | max p8 |
|---|---:|---:|---:|---:|
| cosine (20seed) | **.03514** | **.03081** | .04997 | .04766 |
| untrained_init (20seed) | .01205 | .00562 | .06536 | .02268 |

- cosineの平均は一様 .03125 近傍（period4 +.0039、period8 -.0004）で強い周期的集中なし。5seed pilot（.0446/.0328、max .0664）の結論を20seedで確認。untrainedは高周波側に偏り平均が低いがmax p4 .065と大きい個体あり。
- スペクトル診断は因果的位相多重化の必要十分条件ではない。

## 分散部分空間介入20seed確認（`phase_comm_subspace_intervention_confirm.py` → `phase_comm_subspace_intervention_confirm_results.json`）

同じ確認20seed（8601–8620）で h4→A/B ridge probe（λ=.01, rank4, 20 random draws, batch256）。

| 指標 | 中央値 |
|---|---:|
| recipient→recipient（ベース） | .000904 |
| recipient→donorA | 1.469 |
| A部分空間スワップ→recipient / donorA | .957 / 1.032 |
| B部分空間スワップ→recipient / donorB | 1.025 / .969 |
| A部分空間h5シフト→recipient / shift+1 pairing | .951 / **1.716** |
| random rank4スワップ→recipient 平均 / p05 | .199 / .089 |

- 「ドナー転移が受取より低い」seedは A **9/20**、B **12/20** でほぼ偶然。位相シフト予測対応は **0/20**（.951 vs 1.716）。
- 標的部分空間スワップはランダムrank4平均 .199 より大きく破壊するが、内容転移・位相シフトは生じない。5seedの負/不確定結果を20seedで確認。単一T0=4・ridge linear probe・rank4固定の限定。
