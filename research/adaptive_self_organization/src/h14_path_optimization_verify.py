"""Independent verifier for h14_path_optimization_v1 (zero learning)."""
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

from src.model_kernel_v1 import (  # noqa: E402
    READ, SQRT2, _finite_computation, _index_base, _interval_data, _phi0_value, _poly_coeffs,
)

OUT = ROOT / "experiments" / "h14_path_optimization_v1"
H04_EXP = ROOT / "experiments" / "h04_h06_aggregation_cost_v1"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h04_h06_v1"))
WIDTH, HORIZON = 14, 6
ACTIVE = (1, 3, 5)
HIDDEN = [j for j in range(WIDTH) if j not in (12, 13)]


def raw_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def embed(raw):
    x = np.zeros((len(raw), WIDTH), dtype=np.float64)
    x[:, 0] = 0.5 * raw[:, 0]; x[:, 1] = 0.5 * raw[:, 1]
    return x


def forward_ablate(x, w, c, ablate=None):
    c0f, c1f, c2f, c3f = _poly_coeffs(c)
    base = _index_base(WIDTH, c.shape[0])
    out = np.empty((len(x), HORIZON), dtype=np.float64)
    h = np.array(x, dtype=np.float64, copy=True)
    for step in range(HORIZON):
        z = h @ w.T
        _finite_computation(z, "preactivation")
        h = _phi0_value(z)
        poly, _, _ = _interval_data(z, base, c0f, c1f, c2f, c3f, False)
        h = h + poly
        if ablate is not None:
            h[:, ablate] = 0.0
        out[:, step] = (h[:, READ[0]] - h[:, READ[1]]) / SQRT2
    return out


def nmse(pred, target, invvar):
    r = pred[:, list(ACTIVE)] - target
    return np.mean(r * r, axis=0) * invvar


def main() -> int:
    result = json.loads((OUT / "result.json").read_text(encoding="utf-8"))
    manifest = json.loads((OUT / "h14_manifest.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((OUT / "models.csv").open(encoding="utf-8", newline="")))
    checks = []

    def check(name, ok, detail):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    check("version_zero_learning_and_counts",
          result.get("version") == "h14_path_optimization_v1" and result.get("new_learning_attempts") == 0
          and len(rows) == 48 and all(sum(1 for r in rows if r["arm"] == a) == 12 for a in ("BASELINE", "CAUSAL_AGG", "SHAPE_AGG", "MOVE_COST")),
          f"models={len(rows)}")

    h04_manifest = json.loads((H04_EXP / "h04_manifest.json").read_text(encoding="utf-8"))
    archive_index = {r["relative_path"]: r for r in csv.DictReader((H04_EXP / "archive_manifest.csv").open(encoding="utf-8", newline=""))}
    ds_path = ARCHIVE / h04_manifest["dataset"]["path"]
    ds_ok = raw_hash(ds_path) == h04_manifest["dataset"]["sha256_raw"] == result["source_dataset_sha256"]
    hash_bad = []
    for r in rows:
        rel = r["checkpoint"]
        if rel not in archive_index or raw_hash(ARCHIVE / rel) != archive_index[rel]["sha256"] or archive_index[rel]["sha256"] != r["checkpoint_sha256"]:
            hash_bad.append(r["run_id"])
    check("source_dataset_and_checkpoint_hashes", ds_ok and len(hash_bad) == 0, f"dataset_ok={ds_ok} bad={hash_bad[:5]}")

    data = dict(np.load(ds_path, allow_pickle=False))
    x_val = embed(data["raw_validation"])
    metric_bad = []
    max_d = 0.0
    per_arm_vals = {}
    for r in rows:
        d = np.load(ARCHIVE / r["checkpoint"], allow_pickle=False)
        w, c = np.asarray(d["w"]), np.asarray(d["c"])
        fam = r["family"]
        ytr, yva = data[f"{fam}_train"], data[f"{fam}_validation"]
        invvar = 1.0 / ytr.var(axis=0, ddof=0)
        base_n = nmse(forward_ablate(x_val, w, c), yva, invvar)
        impacts = np.empty((WIDTH, 3))
        for j in range(WIDTH):
            impacts[j] = nmse(forward_ablate(x_val, w, c, j), yva, invvar) - base_n
        mean_imp = impacts.mean(axis=1)
        pos = np.maximum(mean_imp[HIDDEN], 0.0)
        if pos.sum() > 0:
            p = pos / pos.sum(); nz = p[p > 0]
            n_eff = float(np.exp(-np.sum(nz * np.log(nz)))); top1 = float(p.max())
        else:
            n_eff, top1 = 0.0, 0.0
        active_pos = int(np.sum(mean_imp[HIDDEN] > 0))
        rec = json.loads((ARCHIVE / "records" / f"{r['run_id']}.json").read_text(encoding="utf-8"))
        first_pass = None
        for h in rec.get("validation_history", []):
            if h.get("val_pass"):
                first_pass = int(h["update"]); break
        diffs = [abs(n_eff - float(r["effective_neurons"])), abs(top1 - float(r["top1_share"])),
                 abs(active_pos - int(r["active_positive_neurons"]))]
        max_d = max(max_d, max(diffs))
        if max(diffs) > 1e-10 or (r["final_test_pass"] == "True") != bool(rec["final_test_pass"]) or (first_pass != int(r["first_val_pass_update"]) if r["first_val_pass_update"] not in ("", "None") else first_pass is not None):
            metric_bad.append([r["run_id"], diffs])
        per_arm_vals.setdefault(r["arm"], []).append((n_eff, top1, active_pos, bool(rec["final_test_pass"]), first_pass))
    check("model_metrics_replayed", len(metric_bad) == 0 and max_d <= 1e-10, f"max_abs_diff={max_d:.3e} bad={metric_bad[:5]}")

    per_arm = {}
    for arm, vs in per_arm_vals.items():
        per_arm[arm] = {
            "n": len(vs), "final_test_pass_count": int(sum(1 for v in vs if v[3])),
            "median_effective_neurons": float(statistics.median([v[0] for v in vs])),
            "median_top1_share": float(statistics.median([v[1] for v in vs])),
            "median_active_positive_neurons": float(statistics.median([v[2] for v in vs])),
        }
    b, m = per_arm["BASELINE"], per_arm["MOVE_COST"]
    support = bool(m["final_test_pass_count"] >= b["final_test_pass_count"] and m["median_effective_neurons"] < b["median_effective_neurons"])
    verdict = "H14_PATH_OPTIMIZATION_SUPPORTED" if support else "H14_PATH_OPTIMIZATION_NOT_SUPPORTED"
    ana_bad = []
    for arm in per_arm:
        for k in ("n", "final_test_pass_count", "median_effective_neurons", "median_top1_share", "median_active_positive_neurons"):
            if abs(float(per_arm[arm][k]) - float(result["per_arm"][arm][k])) > 1e-12 * max(1.0, abs(float(per_arm[arm][k]))):
                ana_bad.append([arm, k])
    if result["verdict"] != verdict:
        ana_bad.append("verdict")
    check("analysis_and_verdict_recomputed", len(ana_bad) == 0,
          f"verdict={verdict} baseline_n_eff={b['median_effective_neurons']:.4f} move_n_eff={m['median_effective_neurons']:.4f} bad={ana_bad[:5]}")

    mbad = []
    for item in manifest["files"]:
        p = REPO / item["path"]
        digest = text_hash(p) if item["kind"] == "text" else raw_hash(p)
        if not p.is_file() or digest != item["sha256"]:
            mbad.append(item["path"])
    check("manifest_hashes", len(mbad) == 0, f"files={len(manifest['files'])} bad={mbad}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")

    report = {"study": "ARC-AOS", "version": "h14_path_optimization_v1",
              "kind": "zero_new_learning_independent_verification",
              "pass": all(c["pass"] for c in checks),
              "checks_passed": sum(c["pass"] for c in checks), "checks_total": len(checks),
              "checks": checks, "verdict": verdict, "new_learning_attempts": 0}
    (OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
