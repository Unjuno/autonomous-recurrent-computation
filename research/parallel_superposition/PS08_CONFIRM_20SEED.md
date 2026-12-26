# PS08 20seed確認: 資源–品質会計（幅14/28/56、共有 vs 非共有、MLP対照）

2026-12-27 実施。新規20seed学習: 幅14 joint/single×seeds 8801–8820（`ps02_pilot.py --width 14 --tag confirm20_w14`; `ps02_confirm20_w14_runs.csv`, `ps02_confirm20_w14_weights.npz`）および幅56 joint×seeds 8801–8820（`--width 56 --tag confirm20_w56 --modes joint`）を既存の幅28 20seed（`ps02_confirm20_runs.csv`, 同seed）と対にする。集計は `ps08_resource_confirm.py` → `PS08_RESOURCE_CONFIRM.json`、MLP対照は `ps02_mlp_control_confirm.py` → `ps02_mlp_control_confirm_summary.json`。

## 1. 幅14 vs 幅28 vs 幅56（同一20seed、独立群 joint u²/v²/w²）

| 条件 | n | 合格 | median max active NMSE | max | params | 推論MAC/例 (horizon8) |
|---|---:|---:|---:|---:|---:|---:|
| independent w14 joint | 20 | **20/20** | **.001372** | .004796 | **196** | **1,568** |
| independent w28 joint | 20 | 18/20 | .001726 | .013453 | 784 | 6,272 |
| independent w56 joint | 20 | 18/20 | **.002940** | .020676 | 3,136 | 25,088 |

- 20seedで **幅14 jointが 20/20 合格**し、幅28/56より小さい資源（params/MACはw56の1/16）でmedian誤差も最良（.001372 vs .001726/.002940）。ペア比較ではw14が低誤差のseedはw28比10/20（median比 .975）だが、w28の不合格2seed（8817 .0109・8820 .0135）をw14は .0012/.0010 で合格させ通過率を改善。幅14がこの探索範囲の最小合格資源（196 params, 1,568 MAC/例）。**品質は幅56でむしろ悪化し非単調**を20seedで確認。
- これは単一二次タスク族・幅14/28/56・6000更新の限定であり一般のスケーリング則ではない。

## 2. 共有 joint vs 非共有 single（幅14、各20seed）

| 方式 | パラメータ | 推論MAC/例 | 合格 | median max active NMSE |
|---|---:|---:|---:|---:|
| 共有 joint（1モデルで3出力） | **196** | **1,568**（1モデル×horizon8） | **20/20** | .001372 |
| 非共有 single u²/v²/w²（3モデル） | 588（3×） | 4,704（3×, 各horizon8換算） | 各20/20 | .000082 / .000234 / .000251 |

- 共有はパラメータ・MACを **3x削減**し20/20合格を維持。ただし単課題専用モデルは各課題で誤差が約5–17x小さい（専用化の精度利得）。同じ20seedで両方式とも合格しており、共有は資源削減と引き換えに精度を譲る関係。
- 幅28でも同様: 共有784 params/6,272 MACで18/20、非共有3×784=2,352 params、各single 20/20（median .000082/.000241/.000468）。

## 3. PS02 shared-DNN MLP対照 20seed（同一seeds 8801–8820）

| モデル | params | MAC/例 | 合格/20 | median max NMSE | max |
|---|---:|---:|---:|---:|---:|
| derived 3-32-tanh-3 MLP | 227 | 192 | **17/20** | .007509 | .014843 |
| ARC independent w14 joint | 196 | 1,568 | **20/20** | .001372 | .004796 |

- 入力を同時に見て3出力を一度に出すMLP対照は20seedで **17/20**（探索3seedでは3/3）にとどまり、ARC w14 jointの20/20より不安定。ただしMLPはMAC/例192でARC（1,568）より8.2x少なく、事前に全入力を与えられ3出力を同時計算する派生対照であり、ARCの資源優位は主張できない。

## 判定と限界

- PS08の「最小合格資源の記録」は20seedで **幅14・196 params・1,568 MAC/例** を確認。共有は3x少ない資源で20/20合格、非共有は3倍資源で精度向上。累積取得費用（PS06）は不支持のまま。
- 単一タスク族・小規模モデルのみ（幅14/28/56、各20seed）。Transformer比の最終性能目標（params≤1/10, MAC≤1/10, speed≥3x）は依然未達/未検証。
