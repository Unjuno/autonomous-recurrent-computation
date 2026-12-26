# PS07 20seed確認: 凍結WでのIO選択（seeds 8801–8820）

2026-12-27 実施。`ps07_io_selection_confirm.py` → `PS07_IO_SELECTION_CONFIRM.json`。PS02確認20seed独立群 joint 幅28モデル（`ps02_confirm20_weights.npz`）を再学習せず、検証512で読み出し配置を選択しテスト2048で評価（テストは選択に不使用）。探索pilot（`PS07_IO_SELECTION_PILOT.json`, 3seed）と同じ手順。

| 条件 | 候補数 | 選択結果（20seed） | テスト median max NMSE | テスト max NMSE | 固定IOと差 |
|---|---:|---|---:|---:|---|
| 固定IO: pair(12,13), t=2,4,6 | 1 | — | .001726 | .013453 | 基準 |
| 時刻のみ適応: pair(12,13) | 24 | **全20seedで (2,4,6)** | .001726 | .013453 | なし |
| 座標対+時刻適応: 全378対×8時刻 | 9,072 | **全20seedで ((12,13,2),(12,13,4),(12,13,6))** | .001726 | .013453 | なし |

- 20seedでも適応選択は全seedで訓練時固定配置 (12,13)+(2,4,6) を再発見し、テスト誤差は固定IOと完全一致（改善0）。
- 固定IOのテスト3出力全合格は18/20（PS02確認の joint 18/20 と一致）。
- 結論: 学習済みWは既に固定読み出し配置に整合しており、凍結Wでの検証選択は9,072候補を探索しても改善を生まない（選択費用は無駄）。Original ARC の固定IOを変える診断であり、本格的IO学習・吸収条件は未検証。

## common/heterogeneous群への20seed拡張（`ps07_io_selection_groups_confirm.py` → `PS07_IO_SELECTION_GROUPS_CONFIRM.json`）

PS02確認20seedの groups weights（seeds 8901–8920）に同じ凍結W選択を適用。

| 群 | 固定IO 3出力全合格 | 時刻のみ選択 | pair+time選択 | テスト median max NMSE | max |
|---|---:|---|---|---:|---:|
| common | 20/20 | 全20seedで (2,4,6) | 全20seedで (12,13)+(2,4,6) | .000826 | .007017 |
| heterogeneous | 11/20 | 全20seedで (2,4,6) | 全20seedで (12,13)+(2,4,6) | .007975 | .024306 |

- 両群とも20/20で訓練時固定配置を選択し、テスト誤差は固定IOと完全一致（改善0）。合格率はPS02確認の common20/20・hetero11/20と一致。
- 適応IO選択は凍結Wの3群すべてで固定配置を再発見するだけで改善しない。
