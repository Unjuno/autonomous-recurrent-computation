# PS06 探索 pilot: 逐次獲得と保持（replay / joint 対照）

2026-12-27 実施。`PLAN.md` PS06 の最小探索。Original ARC 幅28、入力 u,v ~ U[-0.5,0.5] を座標0,1に一度配置、horizon4、教師 Task A = u²@t=2、Task B = v²@t=4、訓練2048/テスト2048、batch32、FP64 Adam lr0.003 clip1、各phase 3000更新（総6000）、seed 8701–8703。`ps06_cumulative_pilot.py` → `ps06_cumulative_pilot_runs.csv`, `ps06_cumulative_pilot_summary.json`。

| 群 | 内容 | pass A | pass B | both/3 | median A NMSE | median B NMSE |
|---|---|---:|---:|---:|---:|---:|
| no_replay | A(3000)→B(3000) | 0/3 | 3/3 | **0/3** | 0.278 | 5.29e-5 |
| reverse_no_replay | B(3000)→A(3000) | 3/3 | 0/3 | **0/3** | 1.31e-4 | 1.335 |
| replay | A(3000)→A+B joint(3000) | 3/3 | 3/3 | **3/3** | 1.41e-4 | 3.48e-4 |
| joint | A+B joint(6000) | 3/3 | 3/3 | **3/3** | 2.61e-4 | 2.02e-4 |

- 逐次学習のみ（no_replay, 逆順）は新規機能は獲得するが旧機能を忘却し、両立0/3。**replay（phase2で旧+新を同時損失）とjointは3/3で両機能を保持・獲得**（同一総更新6000）。
- 限界: 3探索seed・幅28・1タスク対・定数lr・Adamのみ。PS06が求める減衰GN/制約付きGN/行列フリー近似、関連/無関連事前学習、30%取得費用削減基準、20-seed確認、累積費用比較は未実施。PS06全体は未完了（パイロットはreplay保持を支持）。
