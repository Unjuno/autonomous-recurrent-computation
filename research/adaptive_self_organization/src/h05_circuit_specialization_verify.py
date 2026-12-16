"""Independent verifier for h05_circuit_specialization_v1 (zero learning)."""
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

from src.model_kernel_v1 import (  # noqa: E402
    READ, SQRT2, _finite_computation, _index_base, _interval_data,
    _phi0_value, _poly_coeffs, forward as kernel_forward,
)

OUT = ROOT / "experiments" / "h05_circuit_specialization_v1"
EXP = ROOT / "experiments" / "phase_01_kernel_v1"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_phase1_kernel_v1"))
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


def text_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def embed(raw, width):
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
    result = json.loads((OUT / "result.json").read_text(encoding="utf-8"))
    manifest = json.loads((OUT / "h05_manifest.json").read_text(encoding="utf-8"))
    model_rows = list(csv.DictReader((OUT / "models.csv").open(encoding="utf-8", newline="")))
    impact_rows = list(csv.DictReader((OUT / "impacts.csv").open(encoding="utf-8", newline="")))
    impacts_by_run = {}
    for r in impact_rows:
        impacts_by_run.setdefault(r["run_id"], []).append(r)
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    check("version_zero_learning_and_counts",
          result.get("version") == "h05_circuit_specialization_v1"
          and result.get("new_learning_attempts") == 0
          and len(model_rows) == 12 and len(impact_rows) == 12 * WIDTH
          and all(len(impacts_by_run[r["run_id"]]) == WIDTH for r in model_rows)
          and all(sum(1 for r in model_rows if r["family"] == f) == 3 for f in FAMILIES),
          f"models={len(model_rows)} impact_rows={len(impact_rows)}")

    kernel_manifest = json.loads((EXP / "kernel_manifest.json").read_text(encoding="utf-8"))
    archive_index = {r["relative_path"]: r for r in csv.DictReader(
        (EXP / "archive_manifest.csv").open(encoding="utf-8", newline=""))}
    ds_path = ARCHIVE / "data" / "explore.npz"
    ds_sha = raw_hash(ds_path)
    dataset = dict(np.load(ds_path, allow_pickle=False))
    x = embed(dataset["raw_test"], WIDTH)

    hash_bad = [] if ds_sha == kernel_manifest["datasets"]["explore"]["sha256_raw"] else ["dataset"]
    metric_bad, impact_bad, quality_bad = [], [], []
    max_impact_diff = 0.0
    base_diffs = []
    spec_count = 0
    for mrow in model_rows:
        run_id = mrow["run_id"]
        rel = f"explore/checkpoints/{run_id}/06000.npz"
        path = ARCHIVE / rel
        sha = raw_hash(path)
        if rel not in archive_index or sha != archive_index[rel]["sha256"] or sha != mrow["checkpoint_sha256"]:
            hash_bad.append(run_id)
            continue
        d = np.load(path, allow_pickle=False)
        w, c = np.asarray(d["w"], dtype=np.float64), np.asarray(d["c"], dtype=np.float64)
        ref = kernel_forward(x, w, c, HORIZON, "A2")
        base_pred = forward_ablate(x, w, c, None)
        bdiff = float(np.max(np.abs(ref - base_pred)))
        base_diffs.append(bdiff)
        family = mrow["family"]
        target = dataset[f"{family}_test"]
        invvar = 1.0 / dataset[f"{family}_train"].var(axis=0, ddof=0)
        base_nmse = nmse_outputs(base_pred, target, invvar)
        if bdiff > 1e-12 or not np.allclose(base_nmse, [float(mrow["baseline_nmse_1"]),
                                                         float(mrow["baseline_nmse_2"]),
                                                         float(mrow["baseline_nmse_3"])], atol=1e-12, rtol=0):
            quality_bad.append([run_id, bdiff])
        if bool(np.all(base_nmse <= GATE)) != (mrow["baseline_test_pass"] == "True"):
            quality_bad.append([run_id, "pass_flag"])

        stored = {int(r["neuron"]): r for r in impacts_by_run[run_id]}
        impacts = np.zeros((WIDTH, 3), dtype=np.float64)
        for j in range(WIDTH):
            imp = nmse_outputs(forward_ablate(x, w, c, j), target, invvar) - base_nmse
            impacts[j] = imp
            s = stored.get(j)
            if s is None:
                impact_bad.append([run_id, j, "missing"])
                continue
            val = np.array([float(s["impact_output_1"]), float(s["impact_output_2"]), float(s["impact_output_3"])])
            diff = float(np.max(np.abs(val - imp)))
            max_impact_diff = max(max_impact_diff, diff)
            if diff > 1e-12 or (s["is_hidden"] == "True") != (j not in HIDDEN_EXCLUDED):
                impact_bad.append([run_id, j, diff])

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
        mean_jac = float(statistics.mean([i / u for i, u in zip(inter, union)]))
        counts = [sum(1 for j in hidden if sum(j in s for s in sets) == k) for k in (1, 2, 3)]
        spec = mean_inter < CRITERION
        spec_count += int(spec)
        expected = {
            "effective_neurons": n_eff, "positive_impact_fraction": pos_frac,
            "top10_intersection_mean": mean_inter, "top10_jaccard_mean": mean_jac,
            "intersection_ratio_vs_random": mean_inter / RANDOM_INTERSECTION,
        }
        for k, v in expected.items():
            if abs(float(mrow[k]) - v) > 1e-10 * max(1.0, abs(v)):
                metric_bad.append([run_id, k])
        if (int(mrow["neurons_in_1_top10_set"]) != counts[0]
                or int(mrow["neurons_in_2_top10_sets"]) != counts[1]
                or int(mrow["neurons_in_3_top10_sets"]) != counts[2]
                or (mrow["specialization_criterion_met"] == "True") != spec):
            metric_bad.append([run_id, "counts_or_flag"])

    check("dataset_and_checkpoint_hashes", len(hash_bad) == 0,
          f"bad={hash_bad[:5]}")
    check("baseline_forward_and_quality_replay", len(quality_bad) == 0 and max(base_diffs) <= 1e-12,
          f"max_forward_diff={max(base_diffs):.3e} bad={quality_bad[:5]}")
    check("full_neuron_ablation_replay",
          len(impact_bad) == 0 and max_impact_diff <= 1e-12,
          f"max_impact_diff={max_impact_diff:.3e} bad={impact_bad[:5]}")
    check("model_metrics_recomputed", len(metric_bad) == 0,
          f"bad={metric_bad[:5]}")

    expected_verdict = ("OUTPUT_SPECIALIZATION_OBSERVED" if spec_count >= 9
                        else "NO_CLEAR_OUTPUT_SPECIALIZATION_9_OF_12_CRITERION_NOT_MET")
    check("verdict_and_summary_recomputed",
          result["verdict"] == result["summary"]["verdict"] == expected_verdict
          and int(result["summary"]["models_meeting_specialization_criterion"]) == spec_count
          and result["protocol"]["criterion_threshold"] == CRITERION,
          f"verdict={expected_verdict} models_met={spec_count}/12")

    manifest_bad = []
    for item in manifest["files"]:
        path = REPO / item["path"]
        digest = text_hash(path) if item["kind"] == "text" else raw_hash(path)
        if not path.is_file() or digest != item["sha256"]:
            manifest_bad.append(item["path"])
    check("manifest_hashes", len(manifest_bad) == 0,
          f"files={len(manifest['files'])} bad={manifest_bad}")
    check("all_published_checks_final", all(c["pass"] for c in checks),
          f"prior_checks={len(checks)} passed={sum(c['pass'] for c in checks)}")

    report = {
        "study": "ARC-AOS", "version": "h05_circuit_specialization_v1",
        "kind": "zero_new_learning_independent_verification",
        "pass": all(c["pass"] for c in checks),
        "checks_passed": sum(c["pass"] for c in checks), "checks_total": len(checks),
        "checks": checks, "verdict": expected_verdict, "new_learning_attempts": 0,
    }
    (OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
