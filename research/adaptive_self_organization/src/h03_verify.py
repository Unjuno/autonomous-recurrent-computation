"""Independent verifier for h03_intermittent_plasticity_v1."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_kernel_v1 import forward as kernel_forward  # noqa: E402

EXP_OUT = ROOT / "experiments" / "h03_intermittent_plasticity_v1"
CONFIG_PATH = ROOT / "configs" / "h03_plasticity_v1.json"
MANIFEST_PATH = EXP_OUT / "h03_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h03_plasticity_v1"))


def raw_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def embed(raw, width):
    x = np.zeros((len(raw), width), dtype=np.float64)
    x[:, 0] = 0.5 * raw[:, 0]
    x[:, 1] = 0.5 * raw[:, 1]
    return x


def nmse_outputs(pred, target, invvar, active):
    residual = pred[:, list(active)] - target
    return np.mean(residual * residual, axis=0) * invvar


def main() -> int:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    analysis = json.loads((EXP_OUT / "analysis.json").read_text(encoding="utf-8"))
    runs = list(csv.DictReader((EXP_OUT / "runs.csv").open(encoding="utf-8", newline="")))
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    # 1 pre-run manifest + dataset.
    bad = [rel for rel, info in manifest["text_files"].items()
           if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    ds_path = ARCHIVE / manifest["dataset"]["path"]
    ds_ok = ds_path.is_file() and raw_hash(ds_path) == manifest["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes", len(bad) == 0 and ds_ok,
          f"text_files={len(manifest['text_files'])} bad={bad} dataset_ok={ds_ok}")

    # 2 archive manifest full hash.
    arch_rows = list(csv.DictReader((EXP_OUT / "archive_manifest.csv").open(encoding="utf-8", newline="")))
    arch_bad = []
    for row in arch_rows:
        p = ARCHIVE / row["relative_path"]
        if not p.is_file() or str(p.stat().st_size) != row["bytes"] or raw_hash(p) != row["sha256"]:
            arch_bad.append(row["relative_path"])
    check("archive_manifest_full_hash", len(arch_bad) == 0 and len(arch_rows) >= 37,
          f"files={len(arch_rows)} bytes={sum(int(r['bytes']) for r in arch_rows)} bad={arch_bad[:5]}")

    # 3 run grid + records.
    grid_bad = []
    expected_keys = [(a, f, int(s)) for a in config["arms"] for f in config["families"] for s in config["model_seeds"]]
    seen = []
    for row in runs:
        seen.append((row["arm"], row["family"], int(row["seed"])))
        if row["final_val_pass"] not in ("True", "False") or row["final_test_pass"] not in ("True", "False"):
            grid_bad.append([row["run_id"], "flag_format"])
    if sorted(seen) != sorted(expected_keys) or len(runs) != 36:
        grid_bad.append(["grid_or_count", len(runs)])
    data = dict(np.load(ds_path, allow_pickle=False))
    width, horizon, gate = int(config["width"]), int(config["horizon"]), float(config["gate"])
    active = tuple(int(v) for v in config["active_times"])
    records = {}
    for row in runs:
        rid = row["run_id"]
        rec_path = ARCHIVE / "records" / f"{rid}.json"
        if not rec_path.is_file():
            grid_bad.append([rid, "missing_record"])
            continue
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        records[rid] = rec
        if rec.get("status") != "ok" or int(rec.get("updates_completed", -1)) != int(config["updates"]):
            grid_bad.append([rid, "status"])
        if rec.get("checkpoint") != row["checkpoint"] or rec.get("checkpoint_sha256") != row["checkpoint_sha256"]:
            grid_bad.append([rid, "checkpoint_record_mismatch"])
    check("run_grid_and_records", len(grid_bad) == 0, f"runs={len(runs)} bad={grid_bad[:5]}")

    # 4 checkpoint hashes + final quality replay.
    qual_bad = []
    max_diff = 0.0
    for row in runs:
        rid = row["run_id"]
        rec = records.get(rid)
        if rec is None:
            qual_bad.append([rid, "no_record"])
            continue
        ckpt = ARCHIVE / rec["checkpoint"]
        if not ckpt.is_file() or raw_hash(ckpt) != rec["checkpoint_sha256"]:
            qual_bad.append([rid, "ckpt_hash"])
            continue
        d = np.load(ckpt, allow_pickle=False)
        w, c = np.asarray(d["w"], dtype=np.float64), np.asarray(d["c"], dtype=np.float64)
        family = rec["family"]
        y_train, y_val, y_test = data[f"{family}_train"], data[f"{family}_validation"], data[f"{family}_test"]
        invvar = 1.0 / y_train.var(axis=0, ddof=0)
        x_val, x_test = embed(data["raw_validation"], width), embed(data["raw_test"], width)
        val_nmse = nmse_outputs(kernel_forward(x_val, w, c, horizon, "A2"), y_val, invvar, active)
        test_nmse = nmse_outputs(kernel_forward(x_test, w, c, horizon, "A2"), y_test, invvar, active)
        diff = max(float(np.max(np.abs(val_nmse - np.array(rec["final_val_nmse"])))),
                   float(np.max(np.abs(test_nmse - np.array(rec["final_test_nmse"])))))
        max_diff = max(max_diff, diff)
        if diff > 1e-10:
            qual_bad.append([rid, diff])
        if bool(np.all(val_nmse <= gate)) != bool(rec["final_val_pass"]) or bool(np.all(test_nmse <= gate)) != bool(rec["final_test_pass"]):
            qual_bad.append([rid, "pass_flag"])
        if abs(float(rec["final_test_mean"]) - float(np.mean(test_nmse))) > 1e-12:
            qual_bad.append([rid, "mean"])
        if (row["final_test_pass"] != str(bool(rec["final_test_pass"]))
                or abs(float(row["final_test_mean"]) - float(rec["final_test_mean"])) > 1e-15):
            qual_bad.append([rid, "csv_mismatch"])
    check("final_checkpoint_quality_replay", len(qual_bad) == 0 and max_diff <= 1e-10,
          f"max_abs_diff={max_diff:.3e} bad={qual_bad[:5]}")

    # 5 schedule snapshot audit.
    sched_bad = []
    for row in runs:
        rid = row["run_id"]
        rec = records.get(rid)
        if rec is None:
            continue
        d = np.load(ARCHIVE / rec["checkpoint"], allow_pickle=False)
        arm = rec["arm"]
        c0 = np.asarray(d["c_0"])
        c1 = np.asarray(d["c_1000"])
        c3 = np.asarray(d["c_3000"])
        c4 = np.asarray(d["c_4000"])
        c6 = np.asarray(d["c_6000"])
        cf = np.asarray(d["c"])
        wf = np.asarray(d["w"])
        w0 = np.asarray(d["w_0"])
        def mx(a, b):
            return float(np.max(np.abs(a - b)))
        checks_arm = {
            "FROZEN_AFTER_1000": mx(c1, c3) == 0.0 and mx(c3, c4) == 0.0 and mx(c4, c6) == 0.0 and mx(cf, c6) == 0.0 and mx(c0, c6) > 0.0,
            "PERIODIC_1000": mx(c1, c3) == 0.0 and mx(c3, c4) > 0.0 and mx(c4, c6) == 0.0 and mx(cf, c6) == 0.0 and mx(c0, c6) > 0.0,
            "ALWAYS": mx(c1, c3) > 0.0 and mx(c3, c4) > 0.0 and mx(c4, c6) > 0.0,
        }[arm]
        w_ok = mx(wf, w0) > 0.0
        if not (checks_arm and w_ok):
            sched_bad.append([rid, arm, checks_arm, w_ok])
        diffs = rec["snapshot_diffs"]
        recomputed = {
            "c_1000_vs_3000": mx(c1, c3), "c_3000_vs_4000": mx(c3, c4),
            "c_4000_vs_6000": mx(c4, c6), "c_0_vs_6000": mx(c0, c6),
            "w_0_vs_final": mx(wf, w0),
        }
        for k, v in recomputed.items():
            if v != float(diffs[k]):
                sched_bad.append([rid, k, v, diffs[k]])
    check("schedule_snapshot_audit", len(sched_bad) == 0, f"bad={sched_bad[:5]}")

    # 6 analysis/verdict recompute + ledger.
    per_arm = {}
    for arm in config["arms"]:
        rs = [records[r["run_id"]] for r in runs if r["arm"] == arm]
        per_arm[arm] = {
            "n": len(rs),
            "final_val_pass_count": int(sum(1 for r in rs if r["final_val_pass"])),
            "final_test_pass_count": int(sum(1 for r in rs if r["final_test_pass"])),
            "median_final_mean_test_nmse": float(statistics.median([r["final_test_mean"] for r in rs])),
            "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
        }
    c1 = per_arm["FROZEN_AFTER_1000"]["final_test_pass_count"] >= 11
    c2 = (per_arm["FROZEN_AFTER_1000"]["median_final_mean_test_nmse"]
          <= 1.25 * per_arm["ALWAYS"]["median_final_mean_test_nmse"] + 1e-4)
    c3 = (per_arm["FROZEN_AFTER_1000"]["final_test_pass_count"]
          >= per_arm["ALWAYS"]["final_test_pass_count"])
    verdict = "H03_INTERMITTENT_PLASTICITY_SUPPORTED" if (c1 and c2 and c3) else "H03_INTERMITTENT_PLASTICITY_NOT_SUPPORTED"
    always = {r["family"] + ":" + str(r["seed"]): r for r in records.values() if r["arm"] == "ALWAYS"}
    frozen = {r["family"] + ":" + str(r["seed"]): r for r in records.values() if r["arm"] == "FROZEN_AFTER_1000"}
    paired_med = float(statistics.median([frozen[k]["final_test_mean"] / max(always[k]["final_test_mean"], 1e-300) for k in sorted(always)]))
    ana_bad = []
    for arm in config["arms"]:
        for k in ("n", "final_val_pass_count", "final_test_pass_count", "median_final_mean_test_nmse", "median_cpu_seconds"):
            if abs(float(per_arm[arm][k]) - float(analysis["per_arm"][arm][k])) > 1e-12 * max(1.0, abs(float(per_arm[arm][k]))):
                ana_bad.append([arm, k])
    if (analysis["verdict"] != verdict
            or abs(paired_med - analysis["frozen_over_always_paired_mean_test_nmse_ratio"]["median"]) > 1e-12
            or analysis["new_learning_attempts"] != 36
            or analysis["prior_learning_attempts"] != 1244
            or analysis["cumulative_learning_attempts"] != 1280
            or analysis["global_learning_run_cap"] != 2000):
        ana_bad.append("verdict_or_ledger")
    check("analysis_verdict_and_ledger_recomputed", len(ana_bad) == 0,
          f"verdict={verdict} paired_ratio_median={paired_med:.4f} bad={ana_bad[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks),
          f"prior_checks={len(checks)} passed={sum(c['pass'] for c in checks)}")

    report = {
        "study": "ARC-AOS", "version": "h03_intermittent_plasticity_v1",
        "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks),
        "checks_passed": sum(c["pass"] for c in checks), "checks_total": len(checks),
        "checks": checks, "verdict": verdict,
        "new_learning_attempts": 36,
    }
    (EXP_OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
