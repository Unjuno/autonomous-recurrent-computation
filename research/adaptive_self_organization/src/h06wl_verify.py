"""Verifier for h06_width_lr_replay_v1: artifact + analysis check (GPU training replay is not bitwise reproducible)."""
from __future__ import annotations
import csv, hashlib, json, os, statistics
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
OUT = ROOT / "experiments" / "h06_width_lr_replay_v1"
MAN = OUT / "h06wl_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_width_lr_replay_v1"))


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    cfg = json.loads((ROOT / "configs" / "h06_width_lr_replay_v1.json").read_text(encoding="utf-8"))
    man = json.loads(MAN.read_text(encoding="utf-8"))
    ana = json.loads((OUT / "analysis.json").read_text(encoding="utf-8"))
    runs = list(csv.DictReader((OUT / "runs.csv").open(encoding="utf-8", newline="")))
    checks = []

    def check(n, ok, d):
        checks.append({"name": n, "pass": bool(ok), "detail": d})

    bad = [rel for rel, info in man["text_files"].items() if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    ds = ARCH / man["dataset"]["path"]
    ds_ok = ds.is_file() and raw_hash(ds) == man["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes", len(bad) == 0 and ds_ok, f"text_files={len(man['text_files'])} bad={bad} dataset_ok={ds_ok}")
    arch = list(csv.DictReader((OUT / "archive_manifest.csv").open(encoding="utf-8", newline="")))
    ab = [r["relative_path"] for r in arch if not (ARCH / r["relative_path"]).is_file() or str((ARCH / r["relative_path"]).stat().st_size) != r["bytes"] or raw_hash(ARCH / r["relative_path"]) != r["sha256"]]
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 31, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    expected = {f"H06WL_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}
    seen = {r["run_id"] for r in runs}
    check("run_grid", seen == expected and len(runs) == 18, f"runs={len(runs)}")
    recs = {}
    for row in runs:
        rp = ARCH / "records" / f"{row['run_id']}.json"
        if rp.is_file():
            recs[row["run_id"]] = json.loads(rp.read_text(encoding="utf-8"))
    summary = {}
    for arm in cfg["arms"]:
        rs = [recs[r["run_id"]] for r in runs if r["arm"] == arm]
        def med(fn):
            return float(statistics.median([fn(r) for r in rs]))
        summary[arm] = {
            "n": len(rs), "activation": rs[0]["activation"], "learning_rate": rs[0]["learning_rate"], "width": int(rs[0]["width"]), "device": rs[0]["device"],
            "A_test_pass_count": int(sum(r["final_by_task"]["taskA"]["test_pass"] for r in rs)),
            "B_test_pass_count": int(sum(r["final_by_task"]["taskB"]["test_pass"] for r in rs)),
            "C_test_pass_count": int(sum(r["final_by_task"]["taskC"]["test_pass"] for r in rs)),
            "all_three_pass_count": int(sum(r["all_three_test_pass"] for r in rs)),
            "median_A_test_mean": med(lambda r: r["final_by_task"]["taskA"]["test_mean"]),
            "median_B_test_mean": med(lambda r: r["final_by_task"]["taskB"]["test_mean"]),
            "median_C_test_mean": med(lambda r: r["final_by_task"]["taskC"]["test_mean"]),
            "median_combined_test_mean": med(lambda r: r["final_combined_test_mean"]),
            "params": int(rs[0]["params"]), "median_cpu_seconds": med(lambda r: r["cpu_seconds"]), "median_wall_seconds": med(lambda r: r["wall_seconds"]),
        }
    check("summary_recomputed_from_records", summary == ana["summary"], "summary identical to archived analysis")
    ref_arm = str(cfg["reference_arm"])
    ref = summary[ref_arm]
    best = min(cfg["arms"], key=lambda a: (summary[a]["median_combined_test_mean"], a))
    tuning_improves = bool(
        best != ref_arm
        and summary[best]["median_combined_test_mean"] < ref["median_combined_test_mean"]
        and summary[best]["all_three_pass_count"] >= ref["all_three_pass_count"]
    )
    check("criteria_recomputed", ana["criteria"]["best_arm"] == best and ana["criteria"]["tuning_improves"] == tuning_improves and ana["verdicts"]["overall"] == ("H06_WIDTH_LR_REPLAY_V1_SUPPORTED" if tuning_improves else "H06_WIDTH_LR_REPLAY_V1_NOT_SUPPORTED"), f"best={best} improves={tuning_improves}")
    vb = []
    if ana.get("new_learning_attempts") != 18 or ana.get("prior_learning_attempts") != 3433 or ana.get("cumulative_learning_attempts") != 3451:
        vb.append("ledger")
    check("analysis_ledger_recomputed", len(vb) == 0, f"bad={vb}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h06_width_lr_replay_v1", "kind": "independent_verification_artifact_and_analysis",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": ana.get("verdicts"), "criteria": ana.get("criteria"),
        "new_learning_attempts": 18,
        "replay_bitwise": False,
        "replay_limitation": "GPU training is not bitwise reproducible (cuBLAS nondeterminism amplifies over 6,000 updates; observed max diff 1.157 even with CUBLAS_WORKSPACE_CONFIG=:4096:8). This verifier checks all artifacts, the run grid, the summary recomputed from records and the criteria/verdicts instead of re-running training.",
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
