# PS06 20seed確認: 累積費用と固定予算B誤差（事前登録 seeds 9001–9020）

2026-12-27 実施。`ps06_cost_to_gate_confirm.py`（`ps06_cost_to_gate_confirm_runs.csv`, `ps06_cost_to_gate_confirm_summary.json`）と `ps06_reuse_cost_confirm.py`（`ps06_reuse_cost_confirm_runs.csv`, `ps06_reuse_cost_confirm_summary.json`）。幅28 Original ARC、A=u²@t2、B=v²@t4、horizon4、Adam lr0.003 clip1 batch32。探索 pilot（seeds 8701–8703）の事前登録20seed確認。

## 1. 検証ゲートまでの総更新数（val512, 両タスクNMSE≤.01, 250更新毎, 最大6000）

| モード | ゲート到達 | 中央値ゲート更新（総数、事前含む） | 停止時テスト両合格 |
|---|---:|---:|---:|
| joint（A+B from scratch） | 20/20 | **750**（500×3, 750×17） | 20/20 |
| preA1k_replay（A 1000→A+B joint） | 20/20 | **1250** | 20/20 |
| preA3k_replay（A 3000→A+B joint） | 20/20 | **3250**（3250×18, 3500×2） | 20/20 |

- 20seedでも事前学習込みの総更新数は joint 750 より **+500 / +2500 増加**。累積費用削減の事前予測（preAがjointより少ない総更新でゲート）は全seedで不成立。
- 停止時テストNMSE中央値: joint A .00290/B .00302、preA1k A .000360/B .00269、preA3k A .000307/B .00186（すべて閾値≤.01）。保持はreplay併用で成立するが、総取得費用は削減されない。

## 2. 固定B予算1500更新でのB誤差とA保持（A事前3000更新込み）

| モード | pass B | pass A | pass both | median B NMSE | median A NMSE |
|---|---:|---:|---:|---:|---:|
| scratch_B（Bのみ1500） | 19/20 | 0/20 | 0/20 | .000767 | 2.586 |
| pretrainA_then_B（A3000→B1500） | 20/20 | 0/20 | 0/20 | **.000261** | 0.233 |

- 固定B予算ではA事前学習がB NMSEを **66%低減**（.000767→.000261）し、pass Bは19→20に増えた。しかし **Aは0/20で忘却**（median A .233 ≫ .01）し、事前学習3000更新を含む総費用は増える。
- 結論: 「既存機構を保持しつつ新規獲得費用を下げる累積再利用」は20seedでも不支持。固定予算B誤差の改善はあるが、保持と総費用削減が同時に成立しない。単一タスク対・幅28・Adamのみ・固定予算の限定。
