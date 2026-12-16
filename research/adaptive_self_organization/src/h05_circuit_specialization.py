"""H05/H07 circuit-specialization ablation v1 (zero new learning).

Per-neuron state ablation of 12 frozen kernel-v1 A2 width-56 exploration
checkpoints (4 families x 3 seeds).  Measures output-selective causal neuron
effects and top-10 overlap across the three task outputs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics
import sys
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
    READ,
    SQRT2,
    _finite_computation,
    _index_base,
    _interval_data,
    _phi0_value,
    _poly_coeffs,
    forward as kernel_forward,
)

ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_phase1_kernel_v1"))
EXP = ROOT / "experiments" / "phase_01_kernel_v1"
OUT = ROOT / "experiments" / "h05_circuit_specialization_v1"
VERSION = "h05_circuit_specialization_v1"
FAMILIES = ("polynomial", "nonpolynomial", "recurrent", "mixed")
SEEDS = (2026122101, 2026122102, 2026122103)
WIDTH = 56
HORIZON = 6
ACTIVE = (1, 3, 5)
GATE = 0.01
HIDDEN_EXCLUDED = (12, 13)
TOP_K = 10
HIDDEN_N = WIDTH - len(HIDDEN_EXCLUDED)
RANDOM_INTERSECTION = TOP_K * TOP_K / HIDDEN_N
CRITERION = 0.5 * RANDOM_INTERSECTION


def raw_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def embed(raw: np.ndarray, width: int) -> np.ndarray:
    x = np.zeros((len(raw), width), dtype=np.float64)
    x[:, 0] = 0.5 * raw[:, 0]
    x[:, 1] = 0.5 * raw[:, 1]
    return x


def forward_ablate(x, w, c, ablate=None):
    batch, width = x.shape
    c0f, c1f, c2f, c3f = _poly_coeffs(c)
    base = _index_base(width, c.shape[0])
    outputs = np.empty((batch, HORIZON), dtype=np.float64)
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
        outputs[:, step] = (h[:, READ[0]] - h[:, READ[1]]) / SQRT2
    _finite_computation(outputs, "readout")
    return outputs


def nmse_outputs(pred, target, invvar):
    residual = pred[:, list(ACTIVE)] - target
    return np.mean(residual * residual, axis=0) * invvar


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    kernel_manifest = json.loads((EXP / "kernel_manifest.json").read_text(encoding="utf-8"))
    archive_rows = list(csv.DictReader((EXP / "archive_manifest.csv").open(encoding="utf-8", newline="")))
    archive_index = {r["relative_path"]: r for r in archive_rows}

    ds_path = ARCHIVE / "data" / "explore.npz"
    ds_sha = raw_hash(ds_path)
    if ds_sha != kernel_manifest["datasets"]["explore"]["sha256_raw"]:
        raise SystemExit("explore dataset hash mismatch")
    dataset = dict(np.load(ds_path, allow_pickle=False))
    x = embed(dataset["raw_test"], WIDTH)

    impact_rows = []
    model_rows = []
    for family in FAMILIES:
        for seed in SEEDS:
            run_id = f"A2_N56_{family}_s{seed}"
            rel = f"explore/checkpoints/{run_id}/06000.npz"
            path = ARCHIVE / rel
            ckpt_sha = raw_hash(path)
            if rel not in archive_index or ckpt_sha != archive_index[rel]["sha256"]:
                raise SystemExit(f"checkpoint hash mismatch {run_id}")
            d = np.load(path, allow_pickle=False)
            w = np.asarray(d["w"], dtype=np.float64)
            c = np.asarray(d["c"], dtype=np.float64)
            if w.shape != (WIDTH, WIDTH) or c.shape != (WIDTH, 8):
                raise SystemExit(f"shape mismatch {run_id}")

            ref = kernel_forward(x, w, c, HORIZON, "A2")
            base_pred = forward_ablate(x, w, c, None)
            baseline_match = float(np.max(np.abs(ref - base_pred)))
            if baseline_match > 1e-12:
                raise SystemExit(f"baseline forward mismatch {run_id}: {baseline_match}")

            target = dataset[f"{family}_test"]
            invvar = 1.0 / dataset[f"{family}_train"].var(axis=0, ddof=0)
            base_nmse = nmse_outputs(base_pred, target, invvar)
            if not np.all(np.isfinite(base_nmse)):
                raise SystemExit(f"non-finite baseline {run_id}")

            impacts = np.zeros((WIDTH, 3), dtype=np.float64)
            for j in range(WIDTH):
                pred = forward_ablate(x, w, c, j)
                if not np.all(np.isfinite(pred)):
                    raise SystemExit(f"non-finite ablated output {run_id} neuron {j}")
                impacts[j] = nmse_outputs(pred, target, invvar) - base_nmse
                impact_rows.append({
                    "run_id": run_id, "family": family, "seed": seed, "neuron": j,
                    "is_hidden": j not in HIDDEN_EXCLUDED,
                    "baseline_nmse_1": f"{base_nmse[0]:.17g}",
                    "baseline_nmse_2": f"{base_nmse[1]:.17g}",
                    "baseline_nmse_3": f"{base_nmse[2]:.17g}",
                    "impact_output_1": f"{impacts[j, 0]:.17g}",
                    "impact_output_2": f"{impacts[j, 1]:.17g}",
                    "impact_output_3": f"{impacts[j, 2]:.17g}",
                })

            hidden = [j for j in range(WIDTH) if j not in HIDDEN_EXCLUDED]
            mean_imp = impacts[hidden].mean(axis=1)
            pos = np.maximum(mean_imp, 0.0)
            if pos.sum() > 0:
                p = pos / pos.sum()
                nz = p[p > 0]
                n_eff = float(np.exp(-np.sum(nz * np.log(nz))))
            else:
                n_eff = 0.0
            pos_frac = float(np.mean(mean_imp > 0))
            sets = []
            for o in range(3):
                ranked = sorted(hidden, key=lambda j: (-impacts[j, o], j))
                sets.append(set(ranked[:TOP_K]))
            inter = [len(sets[a] & sets[b]) for a, b in ((0, 1), (0, 2), (1, 2))]
            union = [len(sets[a] | sets[b]) for a, b in ((0, 1), (0, 2), (1, 2))]
            mean_inter = float(statistics.mean(inter))
            jac = [i / u for i, u in zip(inter, union)]
            mean_jac = float(statistics.mean(jac))
            counts = [sum(1 for j in hidden if sum(j in s for s in sets) == k) for k in (1, 2, 3)]
            specialized = bool(mean_inter < CRITERION)
            model_rows.append({
                "run_id": run_id, "family": family, "seed": seed,
                "checkpoint_rel": rel, "checkpoint_sha256": ckpt_sha,
                "baseline_max_forward_diff": f"{baseline_match:.17g}",
                "baseline_nmse_1": f"{base_nmse[0]:.17g}",
                "baseline_nmse_2": f"{base_nmse[1]:.17g}",
                "baseline_nmse_3": f"{base_nmse[2]:.17g}",
                "baseline_test_pass": bool(np.all(base_nmse <= GATE)),
                "effective_neurons": f"{n_eff:.17g}",
                "positive_impact_fraction": f"{pos_frac:.17g}",
                "top10_intersection_mean": f"{mean_inter:.17g}",
                "top10_jaccard_mean": f"{mean_jac:.17g}",
                "random_expected_intersection": f"{RANDOM_INTERSECTION:.17g}",
                "intersection_ratio_vs_random": f"{mean_inter / RANDOM_INTERSECTION:.17g}",
                "neurons_in_1_top10_set": counts[0],
                "neurons_in_2_top10_sets": counts[1],
                "neurons_in_3_top10_sets": counts[2],
                "specialization_criterion_met": specialized,
            })
            print(f"{run_id}: base_pass={bool(np.all(base_nmse <= GATE))} "
                  f"N_eff={n_eff:.2f} overlap={mean_inter:.2f}/{RANDOM_INTERSECTION:.2f} "
                  f"spec={specialized}", flush=True)

    with (OUT / "impacts.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(impact_rows[0].keys()))
        writer.writeheader()
        writer.writerows(impact_rows)
    with (OUT / "models.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(model_rows[0].keys()))
        writer.writeheader()
        writer.writerows(model_rows)

    n_spec = sum(1 for r in model_rows if r["specialization_criterion_met"])
    overall = ("OUTPUT_SPECIALIZATION_OBSERVED" if n_spec >= 9
               else "NO_CLEAR_OUTPUT_SPECIALIZATION_9_OF_12_CRITERION_NOT_MET")
    med = lambda key: float(statistics.median([float(r[key]) for r in model_rows]))
    by_family = {}
    for fam in FAMILIES:
        rs = [r for r in model_rows if r["family"] == fam]
        by_family[fam] = {
            "n": len(rs),
            "specialization_met": int(sum(1 for r in rs if r["specialization_criterion_met"])),
            "median_effective_neurons": float(statistics.median([float(r["effective_neurons"]) for r in rs])),
            "median_top10_intersection": float(statistics.median([float(r["top10_intersection_mean"]) for r in rs])),
            "median_positive_impact_fraction": float(statistics.median([float(r["positive_impact_fraction"]) for r in rs])),
            "baseline_pass_count": int(sum(1 for r in rs if r["baseline_test_pass"])),
        }

    result = {
        "study": "ARC-AOS",
        "version": VERSION,
        "kind": "zero_new_learning_causal_ablation_analysis",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python": __import__("platform").python_version(),
        "numpy": np.__version__,
        "new_learning_attempts": 0,
        "inputs": {
            "archive": str(ARCHIVE),
            "dataset_sha256_raw": ds_sha,
            "families": list(FAMILIES), "seeds": list(SEEDS), "width": WIDTH,
            "horizon": HORIZON, "active_columns": list(ACTIVE),
            "excluded_neurons": list(HIDDEN_EXCLUDED), "hidden_neurons": HIDDEN_N,
        },
        "protocol": {
            "ablation": "set neuron state column to zero after every activation update",
            "top_k": TOP_K,
            "random_expected_intersection": RANDOM_INTERSECTION,
            "criterion_threshold": CRITERION,
            "criterion": "mean pairwise top-10 intersection < 0.5 * random expectation",
            "overall_rule": "OUTPUT_SPECIALIZATION_OBSERVED iff >=9/12 models meet criterion",
        },
        "summary": {
            "models": len(model_rows),
            "models_meeting_specialization_criterion": n_spec,
            "verdict": overall,
            "median_effective_neurons": med("effective_neurons"),
            "median_positive_impact_fraction": med("positive_impact_fraction"),
            "median_top10_intersection": med("top10_intersection_mean"),
            "median_top10_jaccard": med("top10_jaccard_mean"),
            "median_intersection_ratio_vs_random": med("intersection_ratio_vs_random"),
            "by_family": by_family,
        },
        "verdict": overall,
        "limits": ("Single-neuron state ablation in 12 frozen width-56 A2 models, 3 outputs, "
                   "3 seeds/family, one family per model; no cross-family transfer, no "
                   "multi-neuron/circuit ablation, no reward or information-movement cost. "
                   "Positive/negative output specificity is not autonomous circuit formation "
                   "or sharing."),
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
