# PS04 探索 pilot: 共有・独立形成の proxy 診断（zero new learning）

2026-12-27 実施。`PLAN.md` PS04 の最小探索として、PS02 で学習済みの joint モデル（幅28、seed 8701–8703）を用い、内部状態座標の outgoing column を1つずつゼロ化（W[:,j]=0, j=3..27, j∉{12,13}）したときの各出力時刻（t=2,4,6）の NMSE 増加を感度とし、各出力の上位4座標の重なり（intersection/Jaccard）を群間比較した。新規学習なし、`ps04_sharing_pilot.py` → `PS04_SHARING_PILOT.json`。

## 結果（3seed平均、top4内部座標の overlap）

| 群 | 出力 | ペア | 平均 intersection (/4) | 平均 Jaccard |
|---|---|---:|---:|---:|
| independent (u²,v²,w²) | 0=u²,1=v²,2=w² | 0-1 / 0-2 / 1-2 | 2.33 / 2.67 / 2.00 | .422 / .511 / .359 |
| common ((u+v)²/2, uv, u²+v²) | 0,1,2 | 0-1 / 0-2 / 1-2 | 1.67 / 2.33 / 2.00 | .295 / .422 / .359 |
| heterogeneous (u², uv, u⁴) | 0,1,2 | 0-1 / 0-2 / 1-2 | 1.67 / 2.67 / 2.67 | .270 / .511 / .511 |

- どの群でも上位4座標の overlap は中央値 ~0.3–0.5（偶然期待値は 4×4/24=0.67 coords, Jaccard ~0.14）で、ある程度の重なりはあるが、**共通中間群が独立群より多く共有する証拠は得られなかった**（0-1 overlap はむしろ低い）。異種群は一部ペアで高い。
- 限界: 単一タスク族・幅28・3探索seed・テスト256サンプル、outgoing column一括ゼロ化の単一座標感度 proxy のみ。回路同定・因果的共有・完全な PS04 比較ではなく、PS04 は未完了。

## 確認20seedでの再検証（`ps04_sharing_confirm.py`, `PS04_SHARING_CONFIRM.json`）

確認モデル（independent seeds 8801–8820、common/heterogeneous seeds 8901–8920、各20seed）で同じ outgoing-column top4 overlap を集計:

| 群 | Jaccard 0-1 | 0-2 | 1-2 | 1seedあたり共有top座標数平均 |
|---|---:|---:|---:|---:|
| independent | .544 ± .295 | .497 ± .224 | .564 ± .204 | 3.70 |
| common | **.266 ± .188** | **.473 ± .181** | **.368 ± .260** | 3.50 |
| heterogeneous | .345 ± .179 | .604 ± .244 | .438 ± .227 | 3.55 |

- 20seedでも **common群はindependent群より共有top座標が少ない/同程度**（全ペアでJaccardが低い）。共通中間タスクがより共有された内部座標を形成する証拠は確認されず、proxy診断の負の結果を再確認。単一座標ablation proxyの限界は同じ。
