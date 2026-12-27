# PS01–PS08 検証状況サマリ（20seed確認まで、2026-12-27）

探索pilot・事前登録20seed確認・未検証範囲を分けて記録する。

| ID | 探索/pilot | 20seed確認 | 現時点の判定 | 残る未検証 |
|---|---|---|---|---|
| PS01 | 中央区間恒等式 6.2e-16、FD Jacobian 2.2e-10、11×11 grid 0、飽和で破れ 1.55 | 解析検証（seed非依存） | **PASS**（zero-learning） | なし（限定条件内） |
| PS02 | 教師7候補解析実現 ≤2.2e-16; w28 joint 3/3, common/hetero pilot | independent joint **18/20**（5seed 5/5から低下）、common **20/20**、hetero **11/20**、single各20/20、MLP control **17/20** | 共通群は成立、異種群は限定、MLP対照も20seedで低下 | 異種群の改善条件、他タスク族・幅 |
| PS03 | 検出器校正 **PASS**; 5seed介入は負/不確定 | interventions: recall遮断分離15/20・14/20、積ランダムp95超 各1/20、位相シフト予測 **0/20**; subspace: donor転移 9/20・12/20、シフト **0/20**; spectrum: p4 .0351/p8 .0308（一様.03125） | **機構同定は不支持**（20seedでも） | 真の機構、別介入・モデル |
| PS04 | outgoing-column top4 Jaccard proxy 3seed | independent .544/.497/.564、common .266/.473/.368、hetero .345/.604/.438（共有top座標平均3.70/3.50/3.55; topA/topB overlapは偶然水準） | **proxyは負**（commonはindependentより低い） | 因果的共有・回路同定・本格PS04 |
| PS05 | 6条件 pilot + 6条件 extra pilot | fresh **19/20**、scaled **20/20**、extrapolate **2/20**、corner **14/20**、sign 18/20、quadrant 18–19/20、shifted-target 19/20、translated-original **0/20**、concurrent unused **0/20**×2。群拡張: common fresh/scaled/sign **20/20**・extrapolate1/20・corner2/20・concurrent **0/20**、hetero fresh/sign 12/20・scaled18/20・extrapolate/corner/concurrent **0/20** | 支持内は高率（群差あり）、外挿・合成・干渉は明確に失敗 | common/hetero群の合成・干渉、再学習条件、他幅 |
| PS06 | replay保持 3/3（3seed）、cost pilot | 独立対 cost-to-gate: joint **750** vs preA1k **1250** vs preA3k **3250**（各20/20）; 固定B1500: B NMSE **.000767→.000261** だがA忘却 **0/20**; 関連対(u²→u⁴): joint2000/preA1k1750/preA3k3500、ペア中央値差0、30%削減 **3/20** | **累積費用削減は不支持**、replay併用時の両タスクゲートは成立 | GN/減衰GN/行フリー近似、他タスク対、圧縮・統合 |
| PS07 | 3seed選択は固定IOと同一 | 24候補・9,072候補とも **20/20で (12,13)+(2,4,6)** 選択、テスト完全一致（median max .001726, 全出力合格18/20）; groups拡張: common/heteroも各20/20で固定配置選択、median max .000826/.007975、全出力合格20/20・11/20 | **選択は改善なし**（凍結W診断） | 学習可能IO・吸収条件・総費用計測 |
| PS08 | width14/28/56 pilot、MLP速度bench | **w14 joint 20/20**（.001372, 196 params/1,568 MAC）vs w28 18/20（.001726, 784/6,272; paired w14低誤差10/20, median比.975, w28不合格2seedをw14は合格）vs w56 18/20（.002940, max .020676, 3,136/25,088）; 共有w14 vs 非共有3モデル（588/4,704）は両20/20; MLP control 17/20 | **最小合格資源 w14 を確認**、共有は3x資源削減、品質は幅56で悪化し非単調 | 一般スケーリング則、等品質Transformer比較、総取得費用 |

## 最終性能目標との関係（未達）
- 標準バイトレベル step-LM vs byte TF d384: 5k一致比較ではbpc優位だが w2048 params 1.763x/MAC 3.022x/wall 13.9x、w1024 params 0.530x/MAC 0.800x/wall 13.6x。
- 20k一致比較（constant lr）: TF bytes 20k 2.1419/1.9978 bpb（535.7s）に対し、step-LM bytes w1024 2.2051/2.0704（+0.0631/+0.0727、0.530x params/0.800x MAC/7.28x wall）、w2048 2.1762/2.0376（+0.0343/+0.0398、1.763x params/3.022x MAC/7.47x wall）で品質劣位。
- 20k一致比較（cosine lr 5e-4→5e-5）: w1024 **2.0888/1.9343**（TF bytes 20k比 **−0.0531/−0.0635 better**、params0.530x/MAC0.800x/wall 9.99x遅い）、w2048 **2.0105/1.8601**（TF比 **−0.1315/−0.1377 better**、params1.763x/MAC3.022x/wall 10.16x遅い）。学習率スケジュールだけでTF品質を上回った。
- cosine w1024 の **3seed確認（seeds 0–2）**: val **2.0913 ± 0.0026** / test **1.9334 ± 0.0021** bpb（mean wall 4,492.3s, 8.39x遅い）、TF bytes 20k 比 **−0.0506/−0.0644 better**。改善は seed 頑健。
- 狭幅（会計上 ≤0.1x params/MAC）: w320 5k 2.5559/2.4372（TF bytes 5k 2.3798/2.2593比 +0.1761/+0.1779、wall 11.23x）、w512 5k 2.4112/2.2854（+0.0314/+0.0262、11.34x）。**40k cosine**: w320 **2.3360/2.1998**（TF bytes 20k比 +0.1941/+0.2020、21.94x遅い）、w512 **2.1816/2.0384**（TF bytes 20k比 +0.0397/+0.0406、22.06x遅い）。40kでも target-compliant widths は TF bytes 20k に届かない。
- 速度: CPU random-weight batch1 seq64でTF bytes d384が 5.56x/14.55x 速い、GPU batch1 seq64で 21.84x/19.66x 速い。≥3x目標は未達。
- params≤1/10・MAC≤1/10・速度≥3x・累積再利用・自律形成はいずれも **NOT_ACHIEVED/NOT_VERIFIED** のまま。
