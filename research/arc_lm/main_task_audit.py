"""Audit the task inventory stated by origin/main documents (no learning runs)."""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def rd(rel):
    return (ROOT / rel).read_text(encoding="utf-8", errors="ignore")


def table_rows(rel, id_pat, id_col=1, claim_col=2, status_col=3, status_bold=False):
    out = []
    for ln in rd(rel).splitlines():
        if not ln.startswith("|"):
            continue
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) <= max(id_col, claim_col, status_col):
            continue
        ident = parts[id_col].replace("**", "").strip()
        if not re.fullmatch(id_pat, ident):
            continue
        claim = parts[claim_col].replace("**", "").strip()
        status = parts[status_col].replace("**", "").strip()
        out.append({"id": ident, "claim": claim, "status": status})
    return out


def main():
    audit = {}
    # P01-P18 purposes, A01-A12 research objectives
    purpose = rd("docs/research-purpose-ja.md")
    lines = purpose.splitlines()
    P, A = [], []
    for ln in lines:
        if not ln.startswith("|"):
            continue
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) < 5:
            continue
        ident = parts[1]
        if re.fullmatch(r"P\d{2}", ident):
            P.append({"id": ident, "goal": parts[2], "description": parts[3]})
        if re.fullmatch(r"A\d{2}", ident):
            A.append({"id": ident, "goal": parts[2], "problem": parts[3]})
    audit["purposes_P01_P18"] = {"count": len(P), "items": P,
                                  "complete_sequence": [x["id"] for x in P] == [f"P{i:02d}" for i in range(1, 19)]}
    audit["objectives_A01_A12"] = {"count": len(A), "items": A,
                                    "complete_sequence": [x["id"] for x in A] == [f"A{i:02d}" for i in range(1, 13)]}

    # PS01-PS08 proposed plan on main
    ps = table_rows("research/parallel_superposition/PLAN.md", r"PS\d{2}", id_col=1, claim_col=2, status_col=3)
    # the PS table has columns | ID | question | method | -> parts: '', ID, question, method, ''
    ps = [{"id": x["id"], "question": x["claim"], "method": x["status"]} for x in ps]
    ps_dir = ROOT / "research/parallel_superposition"
    ps_files = sorted(p.relative_to(ps_dir).as_posix() for p in ps_dir.rglob("*") if p.is_file())
    audit["parallel_superposition_PS01_PS08"] = {
        "count": len(ps), "items": ps,
        "complete_sequence": [x["id"] for x in ps] == [f"PS{i:02d}" for i in range(1, 9)],
        "files_on_main": ps_files,
        "executed_on_main": len(ps_files) > 1,
    }

    # H01-H16 and R01-R17 ledger
    ledger = rd("research/adaptive_self_organization/HYPOTHESIS_LEDGER.md")
    H, R = [], []
    for ln in ledger.splitlines():
        if not ln.startswith("|"):
            continue
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) < 5:
            continue
        ident = parts[1].replace("**", "").strip()
        if re.fullmatch(r"H\d{2}", ident):
            H.append({"id": ident, "claim": parts[2].replace("**", "").strip(),
                      "status": parts[3].replace("**", "").strip()})
        elif re.fullmatch(r"R\d{2}", ident):
            R.append({"id": ident, "claim": parts[2].replace("**", "").strip(),
                      "status": parts[3].replace("**", "").strip()})
    audit["ledger_H"] = {"count": len(H), "items": H,
                          "complete_sequence": [x["id"] for x in H] == [f"H{i:02d}" for i in range(1, 17)]}
    audit["ledger_R"] = {"count": len(R), "items": R,
                          "complete_sequence": [x["id"] for x in R] == [f"R{i:02d}" for i in range(1, 18)]}

    # final targets section
    targets = []
    in_targets = False
    for ln in ledger.splitlines():
        if ln.startswith("## 3. Final performance targets"):
            in_targets = True
            continue
        if in_targets and ln.startswith("## "):
            break
        if in_targets and ln.startswith("|") and "---" not in ln and "Target vs" not in ln:
            parts = [p.strip() for p in ln.split("|")]
            if len(parts) >= 4:
                targets.append({"target": parts[1].replace("**", ""), "status": parts[2].replace("**", "")})
    audit["final_targets"] = {"count": len(targets), "items": targets}

    # roadmap R1-R5
    roadmap = rd("docs/roadmap.md")
    headings = [m.group(1) for m in re.finditer(r"^## (R\d+)", roadmap, flags=re.M)]
    audit["docs_roadmap"] = {"headings": headings,
                              "complete_sequence": headings == [f"R{i}" for i in range(1, 6)]}

    # research list 01-10 table
    rl = table_rows("research/arc_lm/RESEARCH_LIST_VERIFICATION.md", r"\d{2}", id_col=1, claim_col=2, status_col=3)
    # status is actually last column; re-extract with last non-empty column
    rl_rows = []
    for ln in rd("research/arc_lm/RESEARCH_LIST_VERIFICATION.md").splitlines():
        if not ln.startswith("|"):
            continue
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) >= 6 and re.fullmatch(r"\d{2}", parts[1]):
            rl_rows.append({"id": parts[1], "item": parts[2], "status": parts[-2]})
    audit["research_list_01_10"] = {"count": len(rl_rows), "items": rl_rows,
                                     "complete_sequence": [x["id"] for x in rl_rows] == [f"{i:02d}" for i in range(1, 11)]}

    # root README evidence/open problems table
    readme = rd("README.md")
    open_rows = []
    in_table = False
    for ln in readme.splitlines():
        if ln.startswith("| Result | Status |"):
            in_table = True
            continue
        if in_table and not ln.startswith("|"):
            break
        if in_table and ln.startswith("|") and "---" not in ln:
            parts = [p.strip() for p in ln.split("|")]
            if len(parts) >= 4:
                open_rows.append({"topic": parts[1], "status": parts[2]})
    audit["root_readme_evidence_table"] = {"count": len(open_rows), "items": open_rows}

    # adaptive_self_organization status: phases and next action
    status = json.loads(rd("research/adaptive_self_organization/STATUS.json"))
    audit["aos_status"] = {
        "learning_runs_started": status.get("learning_runs_started"),
        "learning_runs_completed": status.get("learning_runs_completed"),
        "phase_3": status.get("phase_3"), "phase_4": status.get("phase_4"),
        "phase_5": status.get("phase_5"), "phase_6": status.get("phase_6"),
        "phase_7": status.get("phase_7"),
        "next_action": status.get("next_action"),
    }

    # arc_lm all-works verification recorded
    all_work = json.loads(rd("research/adaptive_self_organization/reports/ALL_WORK_VERIFICATION.json"))
    audit["all_work_verification_recorded"] = {"pass": all_work.get("pass"), "checks_passed": all_work.get("checks_passed"),
                                                "checks_total": all_work.get("checks_total"),
                                                "generated_utc": all_work.get("generated_utc")}

    # local data / baselines inventory
    data_dir = ROOT / "research/arc_lm/data"
    audit["arc_lm_data_files"] = {p.name: p.stat().st_size for p in sorted(data_dir.glob("*")) if p.is_file()}
    res = ROOT / "research/arc_lm/results"
    audit["teacher_results"] = sorted(p.name for p in res.glob("teacher*.json"))
    audit["enwik8_teacher_results"] = sorted(p.name for p in res.glob("*teacher*enwik8*"))

    out = ROOT / "research/arc_lm/main_task_audit.json"
    out.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {
        "P_count": len(P), "P_complete": audit["purposes_P01_P18"]["complete_sequence"],
        "A_count": len(A), "A_complete": audit["objectives_A01_A12"]["complete_sequence"],
        "PS_count": len(ps), "PS_complete": audit["parallel_superposition_PS01_PS08"]["complete_sequence"],
        "PS_files_on_main": ps_files,
        "H_count": len(H), "H_complete": audit["ledger_H"]["complete_sequence"],
        "R_count": len(R), "R_complete": audit["ledger_R"]["complete_sequence"],
        "final_targets_count": len(targets),
        "roadmap_headings": headings,
        "research_list_count": len(rl_rows),
        "root_open_rows": len(open_rows),
        "aos_phases_3_7": {k: status.get(k) for k in ("phase_3", "phase_4", "phase_5", "phase_6", "phase_7")},
        "all_work_recorded": f"{all_work.get('checks_passed')}/{all_work.get('checks_total')} pass={all_work.get('pass')}",
        "data": audit["arc_lm_data_files"],
        "teacher_results": audit["teacher_results"],
        "enwik8_teacher_results": audit["enwik8_teacher_results"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("H statuses:")
    for x in H:
        print(" ", x["id"], x["status"][:70])
    print("R statuses:")
    for x in R:
        print(" ", x["id"], x["status"][:70])


if __name__ == "__main__":
    main()
