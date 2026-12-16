"""Independent verifier for zero-learning R12 circuit reuse v2 analysis."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.r12c2_analyze import compute_all, summarize, raw_hash, text_hash, SOURCE_ARCHIVE, SOURCE_ARCHIVE_MANIFEST  # noqa: E402
OUT = ROOT / "experiments" / "r12_circuit_reuse_v2"
CFG = ROOT / "configs" / "r12_circuit_reuse_v2.json"
MAN = OUT / "r12c2_manifest.json"


def main():
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    man = json.loads(MAN.read_text(encoding="utf-8"))
    ana = json.loads((OUT / "result.json").read_text(encoding="utf-8"))
    checks = []

    def check(n, ok, d):
        checks.append({"name": n, "pass": bool(ok), "detail": d})

    bad = [r for r, i in man["files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    src_bad = []
    if raw_hash(SOURCE_ARCHIVE_MANIFEST) != man["source"]["source_archive_manifest_raw_sha256"]:
        src_bad.append("archive_manifest")
    rows = list(csv.DictReader(SOURCE_ARCHIVE_MANIFEST.open(encoding="utf-8", newline="")))
    for row in rows:
        p = SOURCE_ARCHIVE / row["relative_path"]
        if not p.is_file() or str(p.stat().st_size) != row["bytes"] or raw_hash(p) != row["sha256"]:
            src_bad.append(row["relative_path"])
    check("manifest_and_source_archive_hashes", len(bad) == 0 and len(src_bad) == 0, f"files={len(man['files'])} bad={bad} source_files={len(rows)} source_bad={src_bad[:5]}")
    src_recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((SOURCE_ARCHIVE / "records").glob("*.json"))]
    grid_ok = len(src_recs) == 18 and {r["group"] for r in src_recs} == ((set(cfg["groups"]) - {"DEDICATED_PAIR"}) | {"DEDICATED_A", "DEDICATED_B"}) and all(r["status"] == "ok" for r in src_recs)
    check("source_run_grid_and_status", grid_ok, f"records={len(src_recs)} groups={sorted(set(r['group'] for r in src_recs))}")
    re_results = compute_all(cfg)
    re_summary, re_crit, re_verdict = summarize(re_results, cfg)
    maxd = 0.0
    for seed, groups in re_results.items():
        for g, m in groups.items():
            ref = ana["per_seed"][seed][g]
            for k in ("profile_overlap", "top4_jaccard", "shared_neurons_count"):
                maxd = max(maxd, abs(float(m[k]) - float(ref[k])))
            for t in ("taskA", "taskB"):
                for k in ("baseline_mean_nmse", "effective_neurons", "mean_positive_impact"):
                    maxd = max(maxd, abs(float(m[t][k]) - float(ref[t][k])))
    check("per_seed_ablation_metrics_replay", maxd <= 1e-10, f"max_abs_diff={maxd:.3e}")
    vb = []
    if ana["per_seed"] != re_results:
        vb.append("per_seed")
    if ana["summary"] != re_summary:
        vb.append("summary")
    if ana["criteria"] != re_crit or ana["verdict"] != re_verdict:
        vb.append("verdict")
    if ana["new_learning_attempts"] != 0 or ana["prior_learning_attempts"] != 1919 or ana["cumulative_learning_attempts"] != 1919 or ana["global_learning_run_cap"] != 2000:
        vb.append("ledger")
    check("analysis_criteria_verdict_and_ledger_recomputed", len(vb) == 0, f"verdict={re_verdict} criteria={re_crit} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "r12_circuit_reuse_v2", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdict": re_verdict,
        "criteria": re_crit, "new_learning_attempts": 0,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
