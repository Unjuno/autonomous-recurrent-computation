"""H12/R13 inference-cost v1: zero-learning forward-cost measurement.

Measures frozen kernel-v1 final checkpoints on frozen test batches:
  * primary set: major selected cell N56 nonpolynomial, 5 methods x 20 seeds;
  * width-scaling set: exploration, 5 methods x 3 cell widths x 4 families x 3 seeds.

No training, no optimizer, no checkpoint modification.  Each checkpoint and
dataset hash is checked against the frozen kernel-v1 manifests before use.
"""
from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Single-thread BLAS before NumPy import.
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

ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_phase1_kernel_v1"))
EXP = ROOT / "experiments" / "phase_01_kernel_v1"
OUT = ROOT / "experiments" / "h12_inference_cost_v1"
KERNEL_MANIFEST = EXP / "kernel_manifest.json"
ARCHIVE_MANIFEST = EXP / "archive_manifest.csv"

VERSION = "h12_inference_cost_v1"
METHODS = ("A0", "A1", "A2", "A3", "A4")
HORIZON = 6
ACTIVE_TIMES = (1, 3, 5)  # zero-based columns of internal times 2,4,6
GATE = 0.01
BATCH = 2048
REPEATS = 5
INNER_BY_WIDTH = {14: 16, 18: 16, 28: 8, 32: 8, 56: 6, 60: 6}
QUALITY_TOL = 1e-10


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


def forward_call(x: np.ndarray, w: np.ndarray, c: np.ndarray, method: str) -> np.ndarray:
    if method in ("A0", "A4"):
        return original_rollout(x, w, HORIZON)
    return kernel_forward(x, w, c, HORIZON, method)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    kernel_manifest = json.loads(KERNEL_MANIFEST.read_text(encoding="utf-8"))
    manifest_rows = list(csv.DictReader(ARCHIVE_MANIFEST.open(encoding="utf-8", newline="")))
    archive_index = {r["relative_path"]: r for r in manifest_rows}

    # Verify dataset raw hashes.
    datasets = {}
    dataset_hashes = {}
    for stage in ("explore", "major"):
        path = ARCHIVE / "data" / f"{stage}.npz"
        expected = kernel_manifest["datasets"][stage]["sha256_raw"]
        actual = raw_hash(path)
        if actual != expected:
            raise SystemExit(f"dataset hash mismatch {stage}: {actual} != {expected}")
        datasets[stage] = dict(np.load(path, allow_pickle=False))
        dataset_hashes[stage] = actual

    runs_meta = []
    for stage, selector in (
        ("major", lambda r: r["family"] == "nonpolynomial" and int(r["cell_width"]) == 56),
        ("explore", lambda r: True),
    ):
        rec_dir = ARCHIVE / stage / "records"
        for rec_path in sorted(rec_dir.glob("*.json")):
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            if not selector(rec):
                continue
            if rec.get("status") != "ok":
                raise SystemExit(f"non-ok record selected: {rec['run_id']} {rec.get('status')}")
            rel_ckpt = rec["final_checkpoint"].replace("\\", "/")
            archive_rel = f"{stage}/{rel_ckpt}"
            if archive_rel not in archive_index:
                raise SystemExit(f"checkpoint not in archive manifest: {archive_rel}")
            runs_meta.append({
                "set": "major_selected" if stage == "major" else "exploration_width",
                "stage": stage, "record": rec, "archive_rel": archive_rel,
                "checkpoint_path": ARCHIVE / archive_rel,
            })

    rows = []
    cache_x = {}
    for i, meta in enumerate(runs_meta, 1):
        rec = meta["record"]
        stage = meta["stage"]
        run_id = rec["run_id"]
        method = rec["method"]
        width = int(rec["width"])
        cell_width = int(rec["cell_width"])
        family = rec["family"]
        seed = int(rec["seed"])
        inner = INNER_BY_WIDTH[width]

        ckpt_path = meta["checkpoint_path"]
        expected_sha = archive_index[meta["archive_rel"]]["sha256"]
        actual_sha = raw_hash(ckpt_path)
        if actual_sha != expected_sha:
            raise SystemExit(f"checkpoint hash mismatch {run_id}")
        d = np.load(ckpt_path, allow_pickle=False)
        w = np.asarray(d["w"], dtype=np.float64)
        c = np.asarray(d["c"], dtype=np.float64)
        if w.shape != (width, width):
            raise SystemExit(f"weight shape mismatch {run_id}: {w.shape} vs {width}")
        if method in ("A0", "A4") and c.shape != (0, 8):
            raise SystemExit(f"fixed method has coefficients {run_id}: {c.shape}")
        if method == "A1" and c.shape != (1, 8):
            raise SystemExit(f"A1 coefficient shape mismatch {run_id}: {c.shape}")
        if method in ("A2", "A3") and c.shape != (width, 8):
            raise SystemExit(f"adaptive coefficient shape mismatch {run_id}: {c.shape}")

        key = (stage, family, width)
        if key not in cache_x:
            cache_x[key] = embed(datasets[stage]["raw_test"], width)
        x = cache_x[key]
        if len(x) != BATCH:
            raise SystemExit(f"unexpected test batch {len(x)}")

        # Quality recomputation from the loaded checkpoint.
        target = datasets[stage][f"{family}_test"]
        y_train = datasets[stage][f"{family}_train"]
        invvar = 1.0 / y_train.var(axis=0, ddof=0)
        pred = forward_call(x, w, c, method)
        if pred.shape != (BATCH, HORIZON) or not np.all(np.isfinite(pred)):
            raise SystemExit(f"invalid forward output {run_id}")
        residual = pred[:, list(ACTIVE_TIMES)] - target
        nmse = np.mean(residual * residual, axis=0) * invvar
        recorded = np.asarray(rec["final_test_nmse"], dtype=np.float64)
        max_diff = float(np.max(np.abs(nmse - recorded)))
        if max_diff > QUALITY_TOL:
            raise SystemExit(f"quality replay mismatch {run_id}: {max_diff}")
        test_pass_recomputed = bool(np.all(nmse <= GATE))
        test_pass_recorded = bool(rec["final_test_pass"])
        if test_pass_recomputed != test_pass_recorded:
            raise SystemExit(f"test pass flag mismatch {run_id}")

        # Timing: one warm-up block, then REPEATS measured blocks.
        gc.collect()
        for _ in range(inner):
            _ = forward_call(x, w, c, method)
        cpu_blocks, wall_blocks = [], []
        for _ in range(REPEATS):
            t0 = time.process_time()
            w0 = time.perf_counter()
            for _ in range(inner):
                out = forward_call(x, w, c, method)
            cpu_blocks.append(time.process_time() - t0)
            wall_blocks.append(time.perf_counter() - w0)
        if not np.all(np.isfinite(out)):
            raise SystemExit(f"non-finite timed output {run_id}")
        cpu_per_call = float(statistics.median([b / inner for b in cpu_blocks]))
        wall_per_call = float(statistics.median([b / inner for b in wall_blocks]))
        cpu_per_ex = cpu_per_call / BATCH
        wall_per_ex = wall_per_call / BATCH
        if not (cpu_per_call > 0.0 and wall_per_call > 0.0):
            raise SystemExit(f"non-positive timing {run_id}: {cpu_per_call}, {wall_per_call}")

        c_rows = int(c.shape[0])
        dense_mac = HORIZON * width * width
        stored_w = width * width
        stored_c = c_rows * 8
        rows.append({
            "set": meta["set"], "stage": stage, "run_id": run_id, "method": method,
            "cell_width": cell_width, "width": width, "family": family, "seed": seed,
            "checkpoint_rel": meta["archive_rel"], "checkpoint_sha256": actual_sha,
            "batch": BATCH, "horizon": HORIZON, "inner": inner, "repeats": REPEATS,
            "cpu_block_seconds": ";".join(f"{v:.17g}" for v in cpu_blocks),
            "wall_block_seconds": ";".join(f"{v:.17g}" for v in wall_blocks),
            "cpu_seconds_per_call": f"{cpu_per_call:.17g}",
            "wall_seconds_per_call": f"{wall_per_call:.17g}",
            "cpu_seconds_per_example": f"{cpu_per_ex:.17g}",
            "wall_seconds_per_example": f"{wall_per_ex:.17g}",
            "dense_mac_per_example": dense_mac,
            "stored_w_entries": stored_w, "stored_c_entries": stored_c,
            "total_stored_entries": stored_w + stored_c,
            "recomputed_test_nmse_json": json.dumps([float(v) for v in nmse]),
            "recorded_test_nmse_json": json.dumps([float(v) for v in recorded]),
            "max_abs_nmse_diff": f"{max_diff:.17g}",
            "test_pass_recomputed": bool(test_pass_recomputed),
            "test_pass_recorded": bool(test_pass_recorded),
        })
        if i % 20 == 0 or i == len(runs_meta):
            print(f"[{i}/{len(runs_meta)}] {run_id} width={width} cpu/ex={cpu_per_ex:.3e} "
                  f"wall/ex={wall_per_ex:.3e}", flush=True)

    fieldnames = list(rows[0].keys())
    with (OUT / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    def fnum(row, key):
        return float(row[key])

    major = [r for r in rows if r["set"] == "major_selected"]
    explore = [r for r in rows if r["set"] == "exploration_width"]

    # Aggregate primary method summaries.
    method_summary = {}
    for m in METHODS:
        rs = [r for r in major if r["method"] == m]
        method_summary[m] = {
            "n": len(rs),
            "width": sorted({int(r["width"]) for r in rs}),
            "test_pass_count": int(sum(1 for r in rs if r["test_pass_recorded"])),
            "median_test_mean_nmse": float(statistics.median(
                [float(np.mean(json.loads(r["recorded_test_nmse_json"]))) for r in rs])),
            "median_cpu_seconds_per_call": float(statistics.median(
                [fnum(r, "cpu_seconds_per_call") for r in rs])),
            "median_wall_seconds_per_call": float(statistics.median(
                [fnum(r, "wall_seconds_per_call") for r in rs])),
            "median_cpu_seconds_per_example": float(statistics.median(
                [fnum(r, "cpu_seconds_per_example") for r in rs])),
            "median_wall_seconds_per_example": float(statistics.median(
                [fnum(r, "wall_seconds_per_example") for r in rs])),
            "dense_mac_per_example": int(rs[0]["dense_mac_per_example"]),
            "stored_w_entries": int(rs[0]["stored_w_entries"]),
            "stored_c_entries": int(rs[0]["stored_c_entries"]),
            "total_stored_entries": int(rs[0]["total_stored_entries"]),
            "max_abs_nmse_diff": float(max(float(r["max_abs_nmse_diff"]) for r in rs)),
        }

    # Paired seed ratios A2 / comparator on major.
    by_m_seed = {(r["method"], int(r["seed"])): r for r in major}
    seeds = sorted({int(r["seed"]) for r in major})
    ratios = {}
    for comp in ("A0", "A4", "A1"):
        values = []
        for s in seeds:
            a2 = fnum(by_m_seed[("A2", s)], "cpu_seconds_per_example")
            cx = fnum(by_m_seed[(comp, s)], "cpu_seconds_per_example")
            values.append(a2 / cx)
        med = float(statistics.median(values))
        count_less = int(sum(1 for v in values if v < 1.0))
        cheaper = bool(med < 1.0 and count_less >= 16)
        ratios[f"A2_over_{comp}"] = {
            "median": med, "min": float(min(values)), "max": float(max(values)),
            "count_less_than_1": count_less, "n": len(values), "cheaper_flag": cheaper,
            "per_seed": [{"seed": s, "ratio": v} for s, v in zip(seeds, values)],
        }
    a2_pass = method_summary["A2"]["test_pass_count"]
    quality_ge = all(a2_pass >= method_summary[c]["test_pass_count"] for c in ("A0", "A4", "A1"))
    shown = bool(all(ratios[f"A2_over_{c}"]["cheaper_flag"] for c in ("A0", "A4", "A1")) and quality_ge)
    verdict = "H12_INFERENCE_EFFICIENCY_SHOWN" if shown else "H12_INFERENCE_COST_NOT_REDUCED"

    width_scaling = {}
    for m in METHODS:
        per_width = []
        for wdt in sorted({int(r["width"]) for r in explore if r["method"] == m}):
            vals = [fnum(r, "cpu_seconds_per_example") for r in explore
                    if r["method"] == m and int(r["width"]) == wdt]
            per_width.append({"width": wdt, "n": len(vals),
                              "median_cpu_seconds_per_example": float(statistics.median(vals))})
        ws = np.array([x["width"] for x in per_width], dtype=float)
        ms = np.array([x["median_cpu_seconds_per_example"] for x in per_width], dtype=float)
        slope = float(np.polyfit(np.log(ws), np.log(ms), 1)[0]) if len(ws) >= 2 else None
        width_scaling[m] = {"per_width": per_width, "loglog_slope": slope}

    analysis = {
        "version": VERSION,
        "kind": "zero_new_learning_inference_cost_measurement",
        "new_learning_attempts": 0,
        "method_summary_major_selected": method_summary,
        "paired_ratios_major_selected": ratios,
        "quality_ge_all_comparators": bool(quality_ge),
        "verdict": verdict,
        "width_scaling_exploration": width_scaling,
        "counts": {"major_selected": len(major), "exploration_width": len(explore),
                   "total_runs_measured": len(rows)},
    }

    cpu_count = os.cpu_count()
    result = {
        "study": "ARC-AOS",
        "version": VERSION,
        "kind": "zero_new_learning_inference_cost_measurement",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": cpu_count,
        "thread_env": {k: os.environ.get(k) for k in
                       ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "batch": BATCH, "horizon": HORIZON, "repeats": REPEATS,
        "inner_by_width": {str(k): v for k, v in INNER_BY_WIDTH.items()},
        "gate": GATE, "quality_tolerance": QUALITY_TOL,
        "dataset_sha256_raw": dataset_hashes,
        "archive": str(ARCHIVE),
        "counts": analysis["counts"],
        "decision": verdict,
        "analysis": analysis,
        "limits": ("Python/NumPy FP64 CPU forward timing on one machine and one batch size "
                   "for frozen kernel-v1 checkpoints. No Transformer or other architecture "
                   "baseline; no GPU/compiled/hardware-independent speed; dense MAC counts "
                   "exclude activation/spline evaluation; no training or new learning."),
    }
    (OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "decision": verdict,
        "counts": analysis["counts"],
        "method_summary": method_summary,
        "ratios": {k: {kk: vv for kk, vv in v.items() if kk != "per_seed"}
                   for k, v in ratios.items()},
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
