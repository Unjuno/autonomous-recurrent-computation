"""H03/R09 intermittent-plasticity v1 runner (K1 A2, width 14, 36 fresh runs)."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.h03_freeze import family_targets  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402

EXP_OUT = ROOT / "experiments" / "h03_intermittent_plasticity_v1"
CONFIG_PATH = ROOT / "configs" / "h03_plasticity_v1.json"
MANIFEST_PATH = EXP_OUT / "h03_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h03_plasticity_v1"))
VERSION = "h03_intermittent_plasticity_v1"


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


def initial_w(width: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(width, width)))
    signs = np.where(np.diag(r) >= 0, 1.0, -1.0)
    return q * signs


def adaptive_adam(w, c, opt, grad_w, grad_c, update_c, lr):
    arrays = [grad_w.ravel()]
    if update_c:
        arrays.append(grad_c.ravel())
    norm = math.sqrt(sum(float(np.dot(a, a)) for a in arrays))
    if not math.isfinite(norm):
        raise FloatingPointError("non-finite joint gradient norm")
    scale = min(1.0, 1.0 / max(norm, 1e-12))
    t = opt["step"] + 1
    g_w = grad_w * scale
    m_w = 0.9 * opt["m_w"] + 0.1 * g_w
    v_w = 0.999 * opt["v_w"] + 0.001 * g_w * g_w
    new_w = w - lr * (m_w / (1.0 - 0.9 ** t)) / (np.sqrt(v_w / (1.0 - 0.999 ** t)) + 1e-8)
    opt["m_w"], opt["v_w"] = m_w, v_w
    new_c = c
    if update_c:
        g_c = grad_c * scale
        m_c = 0.9 * opt["m_c"] + 0.1 * g_c
        v_c = 0.999 * opt["v_c"] + 0.001 * g_c * g_c
        new_c = c - lr * (m_c / (1.0 - 0.9 ** t)) / (np.sqrt(v_c / (1.0 - 0.999 ** t)) + 1e-8)
        opt["m_c"], opt["v_c"] = m_c, v_c
    opt["step"] = t
    return new_w, new_c, norm


def nmse_outputs(pred, target, invvar, active):
    residual = pred[:, list(active)] - target
    return np.mean(residual * residual, axis=0) * invvar


def main() -> int:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel, info in manifest["text_files"].items():
        if text_hash(REPO / rel) != info["sha256"]:
            raise SystemExit(f"pre-run text hash mismatch: {rel}")
    data_path = ARCHIVE / manifest["dataset"]["path"]
    if raw_hash(data_path) != manifest["dataset"]["sha256_raw"]:
        raise SystemExit("dataset hash mismatch")
    data = dict(np.load(data_path, allow_pickle=False))
    width = int(config["width"])
    horizon = int(config["horizon"])
    active = tuple(int(v) for v in config["active_times"])
    updates = int(config["updates"])
    batch = int(config["batch"])
    lr = float(config["learning_rate"])
    gate = float(config["gate"])
    val_updates = set(int(v) for v in config["validation_updates"])
    snap_updates = set(int(v) for v in config["snapshot_updates"])
    windows = config["c_update_windows"]
    archive_records = ARCHIVE / "records"
    archive_ckpts = ARCHIVE / "checkpoints"
    archive_records.mkdir(parents=True, exist_ok=True)
    archive_ckpts.mkdir(parents=True, exist_ok=True)

    x_train_all = embed(data["raw_train"], width)
    x_val_all = embed(data["raw_validation"], width)
    x_test_all = embed(data["raw_test"], width)

    rows, records = [], []
    for arm in config["arms"]:
        arm_windows = [tuple(int(v) for v in w) for w in windows[arm]]

        def c_active(step: int) -> bool:
            return any(lo <= step <= hi for lo, hi in arm_windows)

        for family in config["families"]:
            y_train_all = data[f"{family}_train"]
            y_val_all = data[f"{family}_validation"]
            y_test_all = data[f"{family}_test"]
            invvar = 1.0 / y_train_all.var(axis=0, ddof=0)
            for seed in config["model_seeds"]:
                seed = int(seed)
                run_id = f"H03_{arm}_{family}_s{seed}"
                wall0, cpu0 = time.perf_counter(), time.process_time()
                w = initial_w(width, seed)
                c = np.zeros((width, 8), dtype=np.float64)
                w_0 = w.copy()
                opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w),
                       "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}
                rng = np.random.default_rng(seed + 900000)
                snapshots = {"c_0": c.copy()}
                val_history = []
                grad_norm_sum, grad_norm_max, clip_steps = 0.0, 0.0, 0

                def eval_val(update: int):
                    pred = kernel_forward(x_val_all, w, c, horizon, "A2")
                    nmse = nmse_outputs(pred, y_val_all, invvar, active)
                    val_history.append({"update": update, "val_nmse": [float(v) for v in nmse],
                                        "val_mean": float(np.mean(nmse)),
                                        "val_pass": bool(np.all(nmse <= gate))})
                    return nmse

                eval_val(0)
                for step in range(1, updates + 1):
                    idx = rng.integers(0, len(x_train_all), batch)
                    xb, yb = x_train_all[idx], y_train_all[idx]
                    upd_c = c_active(step)
                    loss, gw, gc = kernel_loss_grad(
                        xb, yb, w, c, horizon, active, invvar, "A2", compute_grad_c=upd_c)
                    if not math.isfinite(float(loss)):
                        raise FloatingPointError("non-finite loss")
                    w, c, norm = adaptive_adam(w, c, opt, gw, gc if upd_c else None, upd_c, lr)
                    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(c))):
                        raise FloatingPointError("non-finite parameters")
                    grad_norm_sum += norm
                    grad_norm_max = max(grad_norm_max, norm)
                    if norm > float(config["clip"]):
                        clip_steps += 1
                    if step in snap_updates:
                        snapshots[f"c_{step}"] = c.copy()
                    if step in val_updates:
                        eval_val(step)

                pred_tr = kernel_forward(x_train_all, w, c, horizon, "A2")
                pred_te = kernel_forward(x_test_all, w, c, horizon, "A2")
                train_nmse = nmse_outputs(pred_tr, y_train_all, invvar, active)
                test_nmse = nmse_outputs(pred_te, y_test_all, invvar, active)
                val_nmse = nmse_outputs(kernel_forward(x_val_all, w, c, horizon, "A2"),
                                        y_val_all, invvar, active)
                if not (np.all(np.isfinite(train_nmse)) and np.all(np.isfinite(test_nmse))
                        and np.all(np.isfinite(val_nmse))):
                    raise FloatingPointError("non-finite final evaluation")
                ckpt = archive_ckpts / f"{run_id}.npz"
                payload = {"w": w, "c": c, "w_0": w_0, "update": np.array(updates, dtype=np.int64)}
                payload.update({k: v for k, v in snapshots.items()})
                np.savez_compressed(ckpt, **payload)
                wall = time.perf_counter() - wall0
                cpu = time.process_time() - cpu0

                def snapdiff(a: str, b: str) -> float:
                    return float(np.max(np.abs(snapshots[a] - snapshots[b])))

                record = {
                    "run_id": run_id, "version": VERSION, "arm": arm, "family": family,
                    "seed": seed, "width": width, "horizon": horizon, "status": "ok",
                    "updates_completed": updates, "batch": batch, "learning_rate": lr,
                    "c_update_windows": arm_windows, "gate": gate,
                    "final_train_nmse": [float(v) for v in train_nmse],
                    "final_val_nmse": [float(v) for v in val_nmse],
                    "final_test_nmse": [float(v) for v in test_nmse],
                    "final_val_pass": bool(np.all(val_nmse <= gate)),
                    "final_test_pass": bool(np.all(test_nmse <= gate)),
                    "final_train_mean": float(np.mean(train_nmse)),
                    "final_val_mean": float(np.mean(val_nmse)),
                    "final_test_mean": float(np.mean(test_nmse)),
                    "validation_history": val_history,
                    "cpu_seconds": cpu, "wall_seconds": wall,
                    "grad_norm_mean": grad_norm_sum / updates, "grad_norm_max": grad_norm_max,
                    "clip_steps": clip_steps,
                    "snapshot_diffs": {
                        "c_1000_vs_3000": snapdiff("c_1000", "c_3000"),
                        "c_3000_vs_4000": snapdiff("c_3000", "c_4000"),
                        "c_4000_vs_6000": snapdiff("c_4000", "c_6000"),
                        "c_0_vs_6000": snapdiff("c_0", "c_6000"),
                        "w_0_vs_final": float(np.max(np.abs(w - w_0))),
                    },
                    "checkpoint": f"checkpoints/{run_id}.npz",
                    "checkpoint_sha256": raw_hash(ckpt),
                    "generated_utc": datetime.now(timezone.utc).isoformat(),
                }
                rec_path = archive_records / f"{run_id}.json"
                rec_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                records.append(record)
                rows.append({
                    "run_id": run_id, "arm": arm, "family": family, "seed": seed,
                    "width": width, "updates": updates,
                    "final_val_pass": record["final_val_pass"],
                    "final_test_pass": record["final_test_pass"],
                    "final_train_mean": record["final_train_mean"],
                    "final_val_mean": record["final_val_mean"],
                    "final_test_mean": record["final_test_mean"],
                    "final_test_nmse_json": json.dumps(record["final_test_nmse"]),
                    "cpu_seconds": f"{cpu:.17g}", "wall_seconds": f"{wall:.17g}",
                    "c_1000_vs_3000": f"{record['snapshot_diffs']['c_1000_vs_3000']:.17g}",
                    "c_3000_vs_4000": f"{record['snapshot_diffs']['c_3000_vs_4000']:.17g}",
                    "c_4000_vs_6000": f"{record['snapshot_diffs']['c_4000_vs_6000']:.17g}",
                    "c_0_vs_6000": f"{record['snapshot_diffs']['c_0_vs_6000']:.17g}",
                    "w_0_vs_final": f"{record['snapshot_diffs']['w_0_vs_final']:.17g}",
                    "checkpoint": record["checkpoint"], "checkpoint_sha256": record["checkpoint_sha256"],
                })
                print(f"[{len(records)}/36] {run_id} val_pass={record['final_val_pass']} "
                      f"test_pass={record['final_test_pass']} test_mean={record['final_test_mean']:.3e} "
                      f"cpu={cpu:.2f}s", flush=True)

    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    per_arm = {}
    for arm in config["arms"]:
        rs = [r for r in records if r["arm"] == arm]
        per_arm[arm] = {
            "n": len(rs),
            "final_val_pass_count": int(sum(1 for r in rs if r["final_val_pass"])),
            "final_test_pass_count": int(sum(1 for r in rs if r["final_test_pass"])),
            "median_final_mean_test_nmse": float(statistics.median([r["final_test_mean"] for r in rs])),
            "median_final_mean_val_nmse": float(statistics.median([r["final_val_mean"] for r in rs])),
            "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
            "median_wall_seconds": float(statistics.median([r["wall_seconds"] for r in rs])),
            "by_family_test_pass": {
                fam: int(sum(1 for r in rs if r["family"] == fam and r["final_test_pass"]))
                for fam in config["families"]
            },
        }
    always = {r["family"] + ":" + str(r["seed"]): r for r in records if r["arm"] == "ALWAYS"}
    frozen = {r["family"] + ":" + str(r["seed"]): r for r in records if r["arm"] == "FROZEN_AFTER_1000"}
    paired_ratios = [frozen[k]["final_test_mean"] / max(always[k]["final_test_mean"], 1e-300)
                     for k in sorted(always)]
    c1 = per_arm["FROZEN_AFTER_1000"]["final_test_pass_count"] >= 11
    c2 = (per_arm["FROZEN_AFTER_1000"]["median_final_mean_test_nmse"]
          <= 1.25 * per_arm["ALWAYS"]["median_final_mean_test_nmse"] + 1e-4)
    c3 = (per_arm["FROZEN_AFTER_1000"]["final_test_pass_count"]
          >= per_arm["ALWAYS"]["final_test_pass_count"])
    verdict = "H03_INTERMITTENT_PLASTICITY_SUPPORTED" if (c1 and c2 and c3) else "H03_INTERMITTENT_PLASTICITY_NOT_SUPPORTED"
    analysis = {
        "study": "ARC-AOS", "version": VERSION,
        "kind": "new_preregistered_training_study",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "new_learning_attempts": int(config["new_learning_attempts"]),
        "prior_learning_attempts": int(config["prior_learning_attempts"]),
        "cumulative_learning_attempts": int(config["expected_cumulative_after"]),
        "global_learning_run_cap": int(config["global_learning_run_cap"]),
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "per_arm": per_arm,
        "frozen_over_always_paired_mean_test_nmse_ratio": {
            "median": float(statistics.median(paired_ratios)),
            "min": float(min(paired_ratios)), "max": float(max(paired_ratios)),
            "values": paired_ratios,
        },
        "primary_criteria": {
            "frozen_test_pass_ge_11_of_12": bool(c1),
            "frozen_median_nmse_le_1p25_always_plus_1e-4": bool(c2),
            "frozen_test_pass_ge_always": bool(c3),
        },
        "verdict": verdict,
        "limits": ("One width 14, K1 A2, four synthetic families, three fresh seeds, 6,000 updates, "
                   "one CPU/backend. PERIODIC_1000 is time-scheduled, not anomaly-triggered; "
                   "no reward, specialist-circuit, basis-formation or inference claim."),
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": verdict, "per_arm": per_arm,
                      "paired_ratio_median": analysis["frozen_over_always_paired_mean_test_nmse_ratio"]["median"]},
                     indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
