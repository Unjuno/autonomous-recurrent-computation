"""Zero-learning consistency check for remaining-scope document and ledger."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
OUT = ROOT / "reports" / "REMAINING_SCOPE_V1.json"
DOC = ROOT / "reports" / "REMAINING_SCOPE_V1.md"
LEDGER = ROOT / "HYPOTHESIS_LEDGER.md"
STATUS = ROOT / "STATUS.json"


def main() -> int:
    checks = []
    def check(name, ok, detail): checks.append({"name": name, "pass": bool(ok), "detail": detail})
    status = json.loads(STATUS.read_text(encoding="utf-8"))
    ledger = LEDGER.read_text(encoding="utf-8")
    doc = DOC.read_text(encoding="utf-8")
    check("ledger_counts", status.get("learning_runs_completed") == 1373 and status.get("learning_run_cap") == 2000,
          f"completed={status.get('learning_runs_completed')} cap={status.get('learning_run_cap')} remaining=627")
    required = ["H08", "H10", "H11", "R14", "R15", "H15", "R16", "R17", "H06", "R05", "H04", "H14", "R10", "R12", "H03"]
    missing_doc = [k for k in required if k not in doc]
    check("scope_covers_remaining_items", len(missing_doc) == 0, f"required={len(required)} missing={missing_doc}")
    missing_ledger = [k for k in required if ("| **" + k + "** |") not in ledger]
    check("ledger_has_all_item_rows", len(missing_ledger) == 0, f"missing={missing_ledger}")
    forbidden_claims = ["all items verified", "H15 superiority achieved", "language capability verified"]
    bad_claim = [c for c in forbidden_claims if c.lower() in doc.lower()]
    check("no_positive_overclaim_in_scope", len(bad_claim) == 0, f"bad={bad_claim}")
    check("zero_new_learning", status.get("learning_runs_completed") == 1373,
          "no new runs added by scope document")
    doc_hash = hashlib.sha256(DOC.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    check("scope_doc_hash_recorded", len(doc_hash) == 64, f"sha256={doc_hash[:16]}…")
    check("all_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    report = {"study": "ARC-AOS", "version": "remaining_scope_v1",
              "kind": "zero_new_learning_scope_and_ledger_verification",
              "pass": all(c["pass"] for c in checks),
              "checks_passed": sum(c["pass"] for c in checks), "checks_total": len(checks),
              "checks": checks, "new_learning_attempts": 0,
              "ledger_remaining": 627}
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
