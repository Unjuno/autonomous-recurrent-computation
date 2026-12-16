"""Independent verifier v2 for h12_inference_cost_v1 (zero new learning).

Identical to h12_inference_cost_verify.py except one metadata field location:
v1 failed only because result.json has no top-level new_learning_attempts
field (the field is present as 0 in analysis.json). v2 checks zero new
learning via analysis.json new_learning_attempts and result.json kind; all
measurements, hashes, thresholds and decision rules are unchanged. The v1
fail artifact is preserved as verification_v1_fail.json.

Re-checks frozen dataset/checkpoint hashes, recomputes test NMSE from every
measured checkpoint, recomputes timing medians and ratios, analytic MAC and
storage accounting, scaling slopes, decisions and manifest hashes. It does not
reproduce timing noise; timing values are checked for internal arithmetic
consistency from the recorded raw block times.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics
import sys
from pathlib import Path

# Single-thread BLAS before NumPy import, matching the measurement script.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arc.core import rollout as original_rollout  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward  # noqa: E402

OUT = ROOT / "experiments" / "h12_inference_cost_v1"
EXP = ROOT / "experiments" / "phase_01_kernel_v1"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_phase1_kernel_v1"))
HORIZON = 6
GATE = 0.01
BATCH = 2048
ACTIVE = (1, 3, 5)
INNER = {14: 16, 18: 16, 28: 8, 32: 8, 56: 6, 60: 6}
QUALITY_TOL = 1e-10
METHODS = ("A0", "A1", "A2", "A3", "A4")


def raw_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def embed(raw: np.ndarray, width: int) -> np.ndarray:
    x = np.zeros((len(raw), width), dtype=np.float64)
    x[:, 0] = 0.5 * raw[:, 0]
    x[:, 1] = 0.5 * raw[:, 1]
    return x


def forward_call(x, w, c, method):
    if method in ("A0", "A4"):
        return original_rollout(x, w, HORIZON)
    return kernel_forward(x, w, c, HORIZON, method)


def main() -> int:
    result = json.loads((OUT / "result.json").read_text(encoding="utf-8"))
    analysis = json.loads((OUT / "analysis.json").read_text(encoding="utf-8"))
    manifest = json.loads((OUT / "h12_manifest.json").read_text(encoding="utf-8"))
    runs = list(csv.DictReader((OUT / "runs.csv").open(encoding="utf-8", newline="")))
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    kernel_manifest = json.loads((EXP / "kernel_manifest.json").read_text(encoding="utf-8"))
    archive_rows = list(csv.DictReader((EXP / "archive_manifest.csv").open(encoding="utf-8", newline="")))
    archive_index = {r["relative_path"]: r for r in archive_rows}

    major = [r for r in runs if r["set"] == "major_selected"]
    explore = [r for r in runs if r["set"] == "exploration_width"]
    check("version_zero_learning_and_counts",
          result.get("version") == "h12_inference_cost_v1"
          and result.get("kind") == "zero_new_learning_inference_cost_measurement"
          and analysis.get("new_learning_attempts") == 0
          and len(runs) == 280 and len(major) == 100 and len(explore) == 180
          and all(sum(1 for r in major if r["method"] == m) == 20 for m in METHODS)
          and all(sum(1 for r in explore if r["method"] == m) == 36 for m in METHODS)
          and len({int(r["seed"]) for r in major}) == 20
          and BATCH == int(result["batch"]) and HORIZON == int(result["horizon"]),
          f"runs={len(runs)} major={len(major)} explore={len(explore)}")

    # Dataset hashes and full checkpoint/quality replay.
    datasets = {}
    ds_bad = []
    for stage in ("explore", "major"):
        path = ARCHIVE / "data" / f"{stage}.npz"
        actual = raw_hash(path)
        if actual != kernel_manifest["datasets"][stage]["sha256_raw"]:
            ds_bad.append(stage)
        datasets[stage] = dict(np.load(path, allow_pickle=False))
    ckpt_bad, quality_bad = [], []
    max_diff_all = 0.0
    x_cache = {}
    for row in runs:
        rel = row["checkpoint_rel"]
        path = ARCHIVE / rel
        actual = raw_hash(path)
        if rel not in archive_index or actual != archive_index[rel]["sha256"] or actual != row["checkpoint_sha256"]:
            ckpt_bad.append(row["run_id"])
            continue
        d = np.load(path, allow_pickle=False)
        w, c = np.asarray(d["w"], dtype=np.float64), np.asarray(d["c"], dtype=np.float64)
        width, method, family, stage = int(row["width"]), row["method"], row["family"], row["stage"]
        key = (stage, family, width)
        if key not in x_cache:
            x_cache[key] = embed(datasets[stage]["raw_test"], width)
        x = x_cache[key]
        pred = forward_call(x, w, c, method)
        target = datasets[stage][f"{family}_test"]
        y_train = datasets[stage][f"{family}_train"]
        invvar = 1.0 / y_train.var(axis=0, ddof=0)
        nmse = np.mean((pred[:, list(ACTIVE)] - target) ** 2, axis=0) * invvar
        rec_path = ARCHIVE / stage / "records" / f"{row['run_id']}.json"
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        rec_nmse = np.asarray(rec["final_test_nmse"], dtype=np.float64)
        diff = float(np.max(np.abs(nmse - rec_nmse)))
        max_diff_all = max(max_diff_all, diff)
        if diff > QUALITY_TOL or not np.allclose(nmse, json.loads(row["recomputed_test_nmse_json"]), atol=1e-13, rtol=0):
            quality_bad.append([row["run_id"], diff])
        row_pass = row["test_pass_recorded"] == "True"
        if bool(np.all(nmse <= GATE)) != row_pass or bool(np.all(nmse <= GATE)) != bool(rec["final_test_pass"]):
            quality_bad.append([row["run_id"], "pass_flag"])
    check("datasets_and_checkpoint_hashes",
          len(ds_bad) == 0 and len(ckpt_bad) == 0,
          f"datasets_bad={ds_bad} checkpoints_bad={ckpt_bad[:5]}")
    check("independent_quality_replay_all_280",
          len(quality_bad) == 0 and max_diff_all <= QUALITY_TOL,
          f"max_abs_nmse_diff={max_diff_all:.3e} bad={quality_bad[:5]}")

    # Timing arithmetic.
    timing_bad = []
    for row in runs:
        inner = int(row["inner"])
        if inner != INNER[int(row["width"])] or int(row["repeats"]) != 5 or int(row["batch"]) != BATCH:
            timing_bad.append([row["run_id"], "protocol"])
            continue
        cpu_blocks = [float(v) for v in row["cpu_block_seconds"].split(";")]
        wall_blocks = [float(v) for v in row["wall_block_seconds"].split(";")]
        if len(cpu_blocks) != 5 or len(wall_blocks) != 5 or any((not math.isfinite(v) or v <= 0) for v in cpu_blocks + wall_blocks):
            timing_bad.append([row["run_id"], "blocks"])
            continue
        cpu_call = float(row["cpu_seconds_per_call"])
        wall_call = float(row["wall_seconds_per_call"])
        cpu_ex = float(row["cpu_seconds_per_example"])
        wall_ex = float(row["wall_seconds_per_example"])
        if (abs(cpu_call - statistics.median([b / inner for b in cpu_blocks])) > 1e-15 * max(1.0, cpu_call)
                or abs(wall_call - statistics.median([b / inner for b in wall_blocks])) > 1e-15 * max(1.0, wall_call)
                or abs(cpu_ex - cpu_call / BATCH) > 1e-15 * max(1.0, cpu_ex)
                or abs(wall_ex - wall_call / BATCH) > 1e-15 * max(1.0, wall_ex)):
            timing_bad.append([row["run_id"], "median"])
    check("timing_arithmetic_recomputed", len(timing_bad) == 0, f"bad={timing_bad[:5]}")

    # Ratios and verdict.
    by = {(r["method"], int(r["seed"])): r for r in major}
    seeds = sorted({int(r["seed"]) for r in major})
    ratio_bad = []
    recomputed_ratios = {}
    for comp in ("A0", "A4", "A1"):
        vals = [float(by[("A2", s)]["cpu_seconds_per_example"]) / float(by[(comp, s)]["cpu_seconds_per_example"]) for s in seeds]
        med = float(statistics.median(vals))
        count_less = int(sum(1 for v in vals if v < 1.0))
        cheaper = bool(med < 1.0 and count_less >= 16)
        recomputed_ratios[comp] = {"median": med, "count_less": count_less, "cheaper": cheaper}
        pub = analysis["paired_ratios_major_selected"][f"A2_over_{comp}"]
        if (abs(med - pub["median"]) > 1e-15 * max(1.0, med)
                or count_less != pub["count_less_than_1"] or cheaper != pub["cheaper_flag"]
                or pub["n"] != 20):
            ratio_bad.append(comp)
    pass_counts = {m: sum(1 for r in major if r["method"] == m and r["test_pass_recorded"] == "True") for m in METHODS}
    shown = bool(all(recomputed_ratios[c]["cheaper"] for c in ("A0", "A4", "A1"))
                 and all(pass_counts["A2"] >= pass_counts[c] for c in ("A0", "A4", "A1")))
    expected_verdict = "H12_INFERENCE_EFFICIENCY_SHOWN" if shown else "H12_INFERENCE_COST_NOT_REDUCED"
    check("paired_ratios_and_verdict_recomputed",
          len(ratio_bad) == 0 and expected_verdict == analysis["verdict"] == result["decision"]
          and bool(analysis["quality_ge_all_comparators"]) == all(pass_counts["A2"] >= pass_counts[c] for c in ("A0", "A4", "A1")),
          f"verdict={expected_verdict} ratios=" +
          ", ".join(f"A2/{c}={recomputed_ratios[c]['median']:.4f}({recomputed_ratios[c]['count_less']}/20)"
                    for c in ("A0", "A4", "A1")) +
          f" pass_counts={pass_counts}")

    # Analytic MAC/parameter accounting.
    acct_bad = []
    for row in runs:
        width, method = int(row["width"]), row["method"]
        mac = HORIZON * width * width
        rows_c = 0 if method in ("A0", "A4") else (1 if method == "A1" else width)
        c_entries = rows_c * 8
        w_entries = width * width
        if (int(row["dense_mac_per_example"]) != mac or int(row["stored_w_entries"]) != w_entries
                or int(row["stored_c_entries"]) != c_entries
                or int(row["total_stored_entries"]) != w_entries + c_entries):
            acct_bad.append(row["run_id"])
    for m in METHODS:
        ms = analysis["method_summary_major_selected"][m]
        w0 = int(ms["width"][0])
        if (int(ms["dense_mac_per_example"]) != HORIZON * w0 * w0
                or int(ms["n"]) != 20 or int(ms["test_pass_count"]) != pass_counts[m]):
            acct_bad.append("summary:" + m)
    check("analytic_mac_and_storage_accounting", len(acct_bad) == 0, f"bad={acct_bad[:5]}")

    # Width scaling recomputation.
    scaling_bad = []
    for m in METHODS:
        per_width = []
        for wdt in sorted({int(r["width"]) for r in explore if r["method"] == m}):
            vals = [float(r["cpu_seconds_per_example"]) for r in explore if r["method"] == m and int(r["width"]) == wdt]
            per_width.append((wdt, float(statistics.median(vals))))
        ws = np.array([w for w, _ in per_width], dtype=float)
        ms = np.array([v for _, v in per_width], dtype=float)
        slope = float(np.polyfit(np.log(ws), np.log(ms), 1)[0])
        pub = analysis["width_scaling_exploration"][m]
        if (abs(slope - pub["loglog_slope"]) > 1e-12
                or [p["width"] for p in pub["per_width"]] != [int(w) for w in ws]
                or any(abs(p["median_cpu_seconds_per_example"] - v) > 1e-15 * max(1.0, v)
                       for p, (_, v) in zip(pub["per_width"], per_width))):
            scaling_bad.append(m)
    check("width_scaling_recomputed", len(scaling_bad) == 0, f"bad={scaling_bad}")

    # Manifest hashes.
    manifest_bad = []
    for item in manifest["files"]:
        path = REPO / item["path"]
        digest = text_hash(path) if item["kind"] == "text" else raw_hash(path)
        if not path.is_file() or digest != item["sha256"]:
            manifest_bad.append(item["path"])
    check("manifest_hashes", len(manifest_bad) == 0, f"files={len(manifest['files'])} bad={manifest_bad}")
    check("all_published_checks_final",
          all(c["pass"] for c in checks),
          f"prior_checks={len(checks)} passed={sum(c['pass'] for c in checks)}")

    report = {
        "study": "ARC-AOS",
        "version": "h12_inference_cost_v1",
        "kind": "zero_new_learning_independent_verification",
        "pass": all(c["pass"] for c in checks),
        "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks),
        "checks": checks,
        "decision": expected_verdict,
        "new_learning_attempts": 0,
    }
    (OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
