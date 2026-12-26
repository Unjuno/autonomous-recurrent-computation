# recurrent_memory — ARC 自律循環記憶と維持回路の再利用

`PLAN.md` の実行記録。Original ARC（幅14以上、単一密 W、同期更新、固定活性化、座標12・13の固定差分出力）を変更しない。疎構成は診断専用。

| 項目 | 状態 | ファイル |
|---|---|---|
| T0 検出法を既知の回路で検算 | PASS（独立再検算 8/8） | `T0_RESULTS.md`, `t0_detector.py`, `t0_verify.py` |
| T1 自律獲得 (探索80) | FAIL（主課題 joint 幅14 1/5、幅28 2/5、要求4/5以上） | `T1_RESULTS.md`, `t1_explore_*`, `t1_summary.json` |
| T1 原因分析 | 訓練≈テスト、更新数に対し非単調、t=18 の平方再出力に集中 | `t1_diagnose.py`, `t1_diagnose_joint_update_curve.csv` |
| T1 自律獲得 (確認) | 探索ゲート未達のため計画どおり未実施 | — |
| T2 維持計算そのものの再利用の識別 | 未実施 | — |
| T3 単一ループの位相多重記憶 | 未実施 | — |
