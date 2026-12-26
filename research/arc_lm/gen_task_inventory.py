"""Render the audited main task inventory (main_task_audit.json) as markdown."""
from __future__ import annotations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
a = json.loads((HERE / "main_task_audit.json").read_text(encoding="utf-8"))
out = []
w = out.append
w("# origin/main タスク完全インベントリ（監査出力）")
w("")
w("`main_task_audit.py` が origin/main の文書から抽出した全項目。件数: "
  f"P {a['purposes_P01_P18']['count']}, A {a['objectives_A01_A12']['count']}, "
  f"PS {a['parallel_superposition_PS01_PS08']['count']}, H {a['ledger_H']['count']}, "
  f"R {a['ledger_R']['count']}, final targets {a['final_targets']['count']}, "
  f"roadmap {len(a['docs_roadmap']['headings'])}, research list {a['research_list_01_10']['count']}, "
  f"root open table {a['root_readme_evidence_table']['count']}.")
w("")
w("## P01–P18: 実現したい能力（docs/research-purpose-ja.md）")
w("")
w("| ID | 目的 | 内容 |")
w("|---|---|---|")
for x in a["purposes_P01_P18"]["items"]:
    w(f"| {x['id']} | {x['goal']} | {x['description']} |")
w("")
w("## A01–A12: 解明すべき数学的原理・学習技術（docs/research-purpose-ja.md）")
w("")
w("| ID | 研究目的 | 解明すべき問題 |")
w("|---|---|---|")
for x in a["objectives_A01_A12"]["items"]:
    w(f"| {x['id']} | {x['goal']} | {x['problem']} |")
w("")
w("docs の現状記述（line 97）: A01–A05 に部分的な解析・小規模実証があるが、一般的な効率的調整や A06–A12 の統合的達成は未確立。")
w("")
w("## PS01–PS08: 全結合同時作用の検証計画（research/parallel_superposition/PLAN.md）")
w("")
w("| ID | 問い | 方法 |")
w("|---|---|---|")
for x in a["parallel_superposition_PS01_PS08"]["items"]:
    w(f"| {x['id']} | {x['question']} | {x['method']} |")
w("")
w("main 上のファイル: " + ", ".join(a["parallel_superposition_PS01_PS08"]["files_on_main"]) +
  " -> **未実施（計画のみ）**。")
w("")
w("## H01–H16: hypothesis ledger の状態（research/adaptive_self_organization/HYPOTHESIS_LEDGER.md）")
w("")
w("| ID | 状態 | 主張（要約） |")
w("|---|---|---|")
for x in a["ledger_H"]["items"]:
    w(f"| {x['id']} | {x['status'].replace(chr(10), ' ')} | {x['claim'].replace('|', '/')} |")
w("")
w("## R01–R17: research goal ledger の状態（同ファイル）")
w("")
w("| ID | 状態 | 目的（要約） |")
w("|---|---|---|")
for x in a["ledger_R"]["items"]:
    w(f"| {x['id']} | {x['status'].replace(chr(10), ' ')} | {x['claim'].replace('|', '/')} |")
w("")
w("## 最終性能目標（同ファイル section 3）")
w("")
w("| 目標 | 状態 |")
w("|---|---|")
for x in a["final_targets"]["items"]:
    w(f"| {x['target']} | {x['status']} |")
w("")
w("## docs/roadmap.md の研究方針: " + ", ".join(a["docs_roadmap"]["headings"]))
w("")
w("## ルート README の証拠・未解決表")
w("")
w("| 項目 | 状態 |")
w("|---|---|")
for x in a["root_readme_evidence_table"]["items"]:
    w(f"| {x['topic']} | {x['status']} |")
w("")
w("## ARC-AOS（adaptive_self_organization）の未実行フェーズ")
w("")
st = a["aos_status"]
w(f"- learning runs: {st['learning_runs_started']} started / {st['learning_runs_completed']} completed")
w(f"- phase_3..phase_7: {st.get('phase_3')}, {st.get('phase_4')}, {st.get('phase_5')}, {st.get('phase_6')}, {st.get('phase_7')}")
w(f"- next_action (excerpt): {str(st.get('next_action'))[:400]}")
w("")
w("## 研究リスト 01–10 の状態（research/arc_lm/RESEARCH_LIST_VERIFICATION.md）")
w("")
w("| # | 項目 | 状態 |")
w("|---|---|---|")
for x in a["research_list_01_10"]["items"]:
    w(f"| {x['id']} | {x['item']} | {x['status']} |")
w("")
w("## ローカルデータ・ベースライン在庫")
w("")
w("- data files: " + ", ".join(f"{k}={v}" for k, v in a["arc_lm_data_files"].items()))
w("- teacher results: " + ", ".join(a["teacher_results"]) + "; enwik8 teacher results: " + str(a["enwik8_teacher_results"]))
w("- all-work verification recorded: " + a["all_work_verification_recorded"].__str__())
w("")
(HERE / "MAIN_TASK_INVENTORY.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("wrote", HERE / "MAIN_TASK_INVENTORY.md", "lines", len(out))
