# PS05 20seed確認: 独立群 joint モデルのゼロ学習汎化（seeds 8801–8820）

2026-12-27 実施。`ps05_generalization_confirm.py` → `PS05_GENERALIZATION_CONFIRM.json`。PS02確認20seedの独立群 joint 幅28モデル（`ps02_confirm20_weights.npz`, u²/v²/w² @ t=2,4,6, 学習入力 U[-0.5,0.5]）を再学習なしで、探索pilot（`PS05_GENERALIZATION_PILOT.json`, `PS05_EXTRA_PILOT.json`）と同じ12条件で評価。合格は3出力すべて NMSE≤.01（訓練目標分散で正規化）。

| 条件 | 合格/20 | median max NMSE | max max NMSE | 探索pilot(3seed) |
|---|---:|---:|---:|---|
| fresh_same_range | **19/20** | .00177 | .01447 | 3/3 |
| scaled_0.8 | **20/20** | .00082 | .00612 | 3/3 |
| extrapolate_1.2 | **2/20** | **.02287** | .03497 | 0/3 |
| correlated_line | **18/20** | .00191 | .01159 | 3/3 |
| corner_grid | **14/20** | .00795 | .03227 | 2/3 |
| sign_negated | **18/20** | .00183 | .01378 | 3/3 |
| positive_quadrant | **18/20** | .00164 | .03274 | 3/3 |
| mixed_sign_quadrants | **19/20** | .00109 | .02160 | 3/3 |
| translated_shift_target_shifted | **19/20** | .00127 | .01497 | 3/3 |
| translated_shift_target_original | **0/20** | **.42147** | .52342 | 0/3 |
| concurrent_unused_56 | **0/20** | **.39217** | .84598 | 0/3 |
| concurrent_unused_3456 | **0/20** | **.26775** | .93001 | 0/3 |

- 20seedでも **学習支持内の入力・符号反転・同一関数シフトには高率で汎化**（scaled 20/20、その他18–19/20、ただし境界的に .01 を超えるseedが少数あり）。
- **±0.6外挿は 2/20 でほぼ失敗**（median .0229）。
- **オフセット補正を要する前段変換（0/20, .421）**、**未使用座標での同時進行別計算（0/20, .392/.268）** は20seedでも完全に失敗。
- コーナー離散グリッドは 14/20 と不安定さを確認。
- 結論: 学習済み回路の汎化は「学習時の座標・入力支持・関数形」に強く閉じており、PS05の未学習条件（前段変換合成・同時進行計算・外挿）は成立しない。独立群・幅28・単一タスク族の限定。

## 共通中間群・異種群への20seed拡張（`ps05_groups_confirm.py` → `PS05_GROUPS_CONFIRM.json`）

PS02確認20seedの common群（(u+v)²/2, uv, u²+v²; seeds 8901–8920）と heterogeneous群（u², uv, u⁴; seeds 8901–8920）にも同じゼロ学習6条件を適用（独立群は再現一致）。

| 条件 | common 合格/20 (median max) | heterogeneous 合格/20 (median max) | independent 合格/20 (median max) |
|---|---:|---:|---:|
| fresh_same_range | **20/20** (.00079) | 12/20 (.00781) | 19/20 (.00177) |
| scaled_0.8 | **20/20** (.00046) | 18/20 (.00298) | 20/20 (.00082) |
| extrapolate_1.2 | 1/20 (.0173) | **0/20** (.1315) | 2/20 (.0229) |
| sign_negated | **20/20** (.00081) | 12/20 (.00820) | 18/20 (.00183) |
| corner_grid | 2/20 (.0154) | **0/20** (.0377) | 14/20 (.00795) |
| concurrent_unused_56 | **0/20** (.4794) | **0/20** (.1962) | **0/20** (.3922) |

- common群は支持内（fresh/scaled/sign）20/20だが、外挿1/20・corner2/20・同時進行0/20で明確に失敗。
- heterogeneous群は支持内でもfresh/sign 12/20と弱く、外挿・corner・同時進行は0/20。
- 三群すべてで「未使用座標に同時信号を置く干渉」は0/20で頑健に失敗。20seed・幅28・独立/共通/異種の単一タスク族限定。
