# PS06 追加 pilot: A事前学習はB獲得費用を下げるか（累積再利用の検証）

2026-12-27 実施。幅28 Original ARC、入力 u,v ~ U[-0.5,0.5]、A=u²@t2、B=v²@t4、seed 8701–8703、FP64 Adam lr0.003 clip1 batch32。`ps06_reuse_cost_pilot.py` → `ps06_reuse_cost_runs.csv`, `ps06_reuse_cost_summary.json`。

| 条件 | B更新 | pass B | pass A | pass both | median B NMSE | median A NMSE |
|---|---:|---:|---:|---:|---:|---:|
| scratch_B（Bのみ） | 1,500 | 3/3 | 0/3 | **0/3** | 0.000311 | 3.268 |
| pretrainA_then_B（A 3000→B 1500） | 1,500 | 3/3 | 0/3 | **0/3** | **0.000181** | 0.230 |

- A事前学習はBの固定1,500更新でのB誤差を中央値 .000311→.000181 に下げた（約42%低下）が、両条件ともBは3/3合格で、**閾値到達に必要な更新数削減は確認できず**。またAは両条件で忘却（pass A 0/3; pretrain側 A NMSE .230）し、**旧機能保持+新規獲得の同時成立（累積再利用）は不支持**。
- 別途 PS06 replay pilot では phase2でA+B同時損失にするとA/Bとも3/3保持されたが、追加費用削減ではなく保持の維持。最終目標の累積再利用（既存機能を保持し新規獲得費用を削減）は未確立。
- 限界: 3探索seed・単一タスク対・幅28・1予算のみ。
