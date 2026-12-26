# PS08/速度 pilot: 学習済み Original ARC と共有 MLP の実測 CPU 推論時間

2026-12-27 実施。PS02 独立群 joint 学習済みモデル（幅14/28/56、seed 8701–8703、テスト batch 2048、numpy 単スレッド）と、同データで学習した派生ベースライン 3-32-tanh-3 MLP（全入力同時→3出力同時）の順伝播時間を5回計測し中央値を比較。`ps02_speed_bench.py` → `PS02_SPEED_BENCH.json`。

| モデル | params | MAC/例 | 中央値 time/batch2048 | MLP比 | median max NMSE | 合格/3 |
|---|---:|---:|---:|---:|---:|---:|
| MLP 3-32-tanh-3（derived） | 227 | 192 | **3.428 ms** | 1.0 | .00963 | 3/3 |
| ARC w14 | 196 | 1,568 | 10.725 ms | **3.13x** | .000751 | 3/3 |
| ARC w28 | 784 | 6,272 | 23.663 ms | **6.90x** | .00149 | 3/3 |
| ARC w56 | 3,136 | 25,088 | 45.408 ms | **13.24x** | .00104 | 3/3 |

- 学習済み Original ARC は同じCPUでMLPより **3.1–13.2倍遅い**（MAC/例の差 8–131倍と整合）。品質はARCが良い（.00075–.00149 vs .00963、両者閾値≤.01）。
- ただしMLPは全入力を同時入力し3出力を同時出力する上界アーキテクチャ対照であり、Original ARCの単一スカラー時系列出力・固定IO制約とは条件が異なる。同等制約下のTransformer比較は別途（`inference_speed_bench.py`: random-weight CPUでTF d768が6.56x速い）。
- 限界: CPU numpy・batch2048・単一計測セッション・3seed。GPU実測、学習済みTransformerとの同等品質比較、ARM等他ハードは未実施。速度≥3x目標は不支持。
