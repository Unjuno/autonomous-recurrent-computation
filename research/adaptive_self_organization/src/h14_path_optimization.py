"""H14/R10 reward-driven path-optimization proxy v1 (zero new learning).

Re-analyzes frozen H04/H06 checkpoints: causal state-ablation effective neuron
count (width-usage proxy) across arms.
"""
from __future__ import annotations

import csv, hashlib, json, os, statistics, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_kernel_v1 import (  # noqa: E402
    READ, SQRT2, _finite_computation, _index_base, _interval_data,
    _phi0_value, _poly_coeffs,
)

H04_EXP = ROOT / "experiments" / "h04_h06_aggregation_cost_v1"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h04_h06_v1"))
OUT = ROOT / "experiments" / "h14_path_optimization_v1"
VERSION = "h14_path_optimization_v1"
WIDTH, HORIZON, GATE = 14, 6, 0.01
ACTIVE = (1, 3, 5)
HIDDEN = [j for j in range(WIDTH) if j not in (12, 13)]


def raw_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def embed(raw, width):
    x = np.zeros((len(raw), width), dtype=np.float64)
    x[:, 0] = 0.5 * raw[:, 0]; x[:, 1] = 0.5 * raw[:, 1]
    return x


def forward_ablate(x, w, c, ablate=None):
    batch, width = x.shape
    c0f, c1f, c2f, c3f = _poly_coeffs(c)
    base = _index_base(width, c.shape[0])
    out = np.empty((batch, HORIZON), dtype=np.float64)
    h = np.array(x, dtype=np.float64, copy=True)
    for step in range(HORIZON):
        with np.errstate(over="ignore", invalid="ignore"):
            z = h @ w.T
        _finite_computation(z, "preactivation")
        h = _phi0_value(z)
        poly, _, _ = _interval_data(z, base, c0f, c1f, c2f, c3f, False)
        h = h + poly
        if ablate is not None:
            h[:, ablate] = 0.0
        out[:, step] = (h[:, READ[0]] - h[:, READ[1]]) / SQRT2
    return out


def nmse_outputs(pred, target, invvar):
    r = pred[:, list(ACTIVE)] - target
    return np.mean(r * r, axis=0) * invvar


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "configs" / "h04_h06_v1.json").read_text(encoding="utf-8"))
    h04_manifest = json.loads((H04_EXP / "h04_manifest.json").read_text(encoding="utf-8"))
    archive_index = {r["relative_path"]: r for r in csv.DictReader(
        (H04_EXP / "archive_manifest.csv").open(encoding="utf-8", newline=""))}
    ds_path = ARCHIVE / h04_manifest["dataset"]["path"]
    if raw_hash(ds_path) != h04_manifest["dataset"]["sha256_raw"]:
        raise SystemExit("dataset hash mismatch")
    data = dict(np.load(ds_path, allow_pickle=False))
    x_val = embed(data["raw_validation"], WIDTH)

    rows, records = [], []
    for arm in config["arms"]:
        for family in config["families"]:
            y_train, y_val = data[f"{family}_train"], data[f"{family}_validation"]
            invvar = 1.0 / y_train.var(axis=0, ddof=0)
            for seed in config["model_seeds"]:
                seed = int(seed)
                run_id = f"H04_{arm}_{family}_s{seed}"
                rel = f"checkpoints/{run_id}.npz"
                rec_path = ARCHIVE / "records" / f"{run_id}.json"
                rec = json.loads(rec_path.read_text(encoding="utf-8"))
                if rel not in archive_index or raw_hash(ARCHIVE / rel) != archive_index[rel]["sha256"]:
                    raise SystemExit(f"checkpoint hash mismatch {run_id}")
                d = np.load(ARCHIVE / rel, allow_pickle=False)
                w, c = np.asarray(d["w"], dtype=np.float64), np.asarray(d["c"], dtype=np.float64)
                base_n = nmse_outputs(forward_ablate(x_val, w, c), y_val, invvar)
                impacts = np.empty((WIDTH, 3))
                for j in range(WIDTH):
                    impacts[j] = nmse_outputs(forward_ablate(x_val, w, c, j), y_val, invvar) - base_n
                mean_imp = impacts.mean(axis=1)
                pos = np.maximum(mean_imp[HIDDEN], 0.0)
                if pos.sum() > 0:
                    p = pos / pos.sum()
                    nz = p[p > 0]
                    n_eff = float(np.exp(-np.sum(nz * np.log(nz))))
                    top1 = float(p.max())
                else:
                    n_eff, top1 = 0.0, 0.0
                active_pos = int(np.sum(mean_imp[HIDDEN] > 0.0))
                first_pass = None
                for hrow in rec.get("validation_history", []):
                    if hrow.get("val_pass"):
                        first_pass = int(hrow["update"]); break
                row = {
                    "run_id": run_id, "arm": arm, "family": family, "seed": seed,
                    "final_test_pass": bool(rec["final_test_pass"]),
                    "final_test_mean": float(rec["final_test_mean"]),
                    "effective_neurons": n_eff, "top1_share": top1,
                    "active_positive_neurons": active_pos,
                    "mean_impact_sum_hidden": float(pos.sum() * 0 + mean_imp[HIDDEN].sum()),
                    "mean_impact_mean_hidden": float(mean_imp[HIDDEN].mean()),
                    "first_val_pass_update": first_pass,
                    "checkpoint": rel, "checkpoint_sha256": archive_index[rel]["sha256"],
                }
                rows.append(row); records.append((run_id, arm, family, seed, n_eff, top1, active_pos, first_pass, bool(rec["final_test_pass"])))
    with (OUT / "models.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    per_arm = {}
    for arm in config["arms"]:
        rs = [r for r in rows if r["arm"] == arm]
        per_arm[arm] = {
            "n": len(rs),
            "final_test_pass_count": int(sum(1 for r in rs if r["final_test_pass"])),
            "median_effective_neurons": float(statistics.median([r["effective_neurons"] for r in rs])),
            "median_top1_share": float(statistics.median([r["top1_share"] for r in rs])),
            "median_active_positive_neurons": float(statistics.median([r["active_positive_neurons"] for r in rs])),
            "median_first_val_pass_update": float(statistics.median([r["first_val_pass_update"] for r in rs if r["first_val_pass_update"] is not None])) if any(r["first_val_pass_update"] is not None for r in rs) else None,
        }
    base = {r["family"] + ":" + str(r["seed"]): r for r in rows if r["arm"] == "BASELINE"}
    move = {r["family"] + ":" + str(r["seed"]): r for r in rows if r["arm"] == "MOVE_COST"}
    ratios = [move[k]["effective_neurons"] / max(base[k]["effective_neurons"], 1e-300) for k in sorted(base)]
    b, m = per_arm["BASELINE"], per_arm["MOVE_COST"]
    support = bool(m["final_test_pass_count"] >= b["final_test_pass_count"] and m["median_effective_neurons"] < b["median_effective_neurons"])
    verdict = "H14_PATH_OPTIMIZATION_SUPPORTED" if support else "H14_PATH_OPTIMIZATION_NOT_SUPPORTED"
    result = {
        "study": "ARC-AOS", "version": VERSION, "kind": "zero_new_learning_path_usage_proxy_analysis",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "new_learning_attempts": 0,
        "source_study": "h04_h06_aggregation_cost_v1", "source_dataset_sha256": h04_manifest["dataset"]["sha256_raw"],
        "counts": {"models": len(rows)}, "per_arm": per_arm,
        "paired_move_over_base_effective_neurons": {"median": float(statistics.median(ratios)), "min": float(min(ratios)), "max": float(max(ratios))},
        "verdict": verdict,
        "limits": ("Width fixed 14, horizon fixed 6; causal state-ablation effective-neuron proxy on validation 512; "
                   "uses existing MOVE_COST reward from H04/H06 study. No reduced-width/horizon training, no new reward, "
                   "no gate/pruning, no path-circuit measurement. Narrow proxy only."),
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
