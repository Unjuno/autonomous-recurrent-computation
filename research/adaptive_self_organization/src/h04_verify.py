"""Independent verifier for h04_h06_aggregation_cost_v1."""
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
    READ, SQRT2, _finite_computation, _index_base, _interval_data,
    _phi0_value, _poly_coeffs, forward as kernel_forward,
)

EXP_OUT = ROOT / "experiments" / "h04_h06_aggregation_cost_v1"
CONFIG_PATH = ROOT / "configs" / "h04_h06_v1.json"
MANIFEST_PATH = EXP_OUT / "h04_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h04_h06_v1"))
HIDDEN_EXCLUDED = (12, 13)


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
    x[:, 0] = 0.5 * raw[:, 0]; x[:, 1] = 0.5 * raw[:, 1]
    return x


def forward_ablate(x, w, c, horizon, ablate=None):
    batch, width = x.shape
    c0f, c1f, c2f, c3f = _poly_coeffs(c)
    base = _index_base(width, c.shape[0])
    outputs = np.empty((batch, horizon), dtype=np.float64)
    h = np.array(x, dtype=np.float64, copy=True)
    for step in range(horizon):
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


def nmse_outputs(pred, target, invvar, active):
    r = pred[:, list(active)] - target
    return np.mean(r * r, axis=0) * invvar


def diagnostics(x_val, y_val, invvar, active, horizon, w, c):
    base = forward_ablate(x_val, w, c, horizon)
    base_n = nmse_outputs(base, y_val, invvar, active)
    width = w.shape[0]
    impacts = np.empty((width, 3))
    for j in range(width):
        impacts[j] = nmse_outputs(forward_ablate(x_val, w, c, horizon, j), y_val, invvar, active) - base_n
    q = np.maximum(impacts, 0.0)
    sums = q.sum(axis=1, keepdims=True)
    q = np.where(sums > 1e-12, q / np.maximum(sums, 1e-300), 0.0)
    hidden = [j for j in range(width) if j not in HIDDEN_EXCLUDED]
    qh = q[hidden]
    S = np.exp(-np.abs(qh[:, None, :] - qh[None, :, :]).sum(axis=2))
    np.fill_diagonal(S, 0.0)
    M = len(hidden) * (len(hidden) - 1) / 2.0
    pair_d = np.abs(qh[:, None, :] - qh[None, :, :]).sum(axis=2)
    profile_l1 = float(0.5 * np.sum(pair_d) / M)
    rms = np.sqrt(((c[hidden][:, None, :] - c[hidden][None, :, :]) ** 2).mean(axis=2))
    tri = np.triu_indices(len(hidden), k=1)
    weighted = float(np.sum(S[tri] * rms[tri]) / max(float(np.sum(S[tri])), 1e-300))
    unweighted = float(np.mean(rms[tri]))
    return weighted, unweighted, profile_l1, float(np.mean(np.abs(w)))


def main() -> int:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    analysis = json.loads((EXP_OUT / "analysis.json").read_text(encoding="utf-8"))
    runs = list(csv.DictReader((EXP_OUT / "runs.csv").open(encoding="utf-8", newline="")))
    checks = []

    def check(name, ok, detail):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    bad = [rel for rel, info in manifest["text_files"].items()
           if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    ds_path = ARCHIVE / manifest["dataset"]["path"]
    ds_ok = ds_path.is_file() and raw_hash(ds_path) == manifest["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes", len(bad) == 0 and ds_ok,
          f"text_files={len(manifest['text_files'])} bad={bad} dataset_ok={ds_ok}")

    arch_rows = list(csv.DictReader((EXP_OUT / "archive_manifest.csv").open(encoding="utf-8", newline="")))
    arch_bad = [r["relative_path"] for r in arch_rows
                if not (ARCHIVE / r["relative_path"]).is_file()
                or str((ARCHIVE / r["relative_path"]).stat().st_size) != r["bytes"]
                or raw_hash(ARCHIVE / r["relative_path"]) != r["sha256"]]
    check("archive_manifest_full_hash", len(arch_bad) == 0 and len(arch_rows) >= 49,
          f"files={len(arch_rows)} bytes={sum(int(r['bytes']) for r in arch_rows)} bad={arch_bad[:5]}")

    data = dict(np.load(ds_path, allow_pickle=False))
    width, horizon, gate = int(config["width"]), int(config["horizon"]), float(config["gate"])
    active = tuple(int(v) for v in config["active_times"])
    expected = [(a, f, int(s)) for a in config["arms"] for f in config["families"] for s in config["model_seeds"]]
    seen = [(r["arm"], r["family"], int(r["seed"])) for r in runs]
    records = {}
    grid_bad = [] if sorted(seen) == sorted(expected) and len(runs) == 48 else [["grid", len(runs)]]
    for row in runs:
        rid = row["run_id"]
        rec_path = ARCHIVE / "records" / f"{rid}.json"
        if not rec_path.is_file():
            grid_bad.append([rid, "missing_record"]); continue
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        records[rid] = rec
        want_pu = 0 if rec["arm"] in ("BASELINE", "MOVE_COST") else int(config["updates"]) // int(config["profile_interval"])
        if rec.get("status") != "ok" or int(rec.get("updates_completed", -1)) != int(config["updates"]) or int(rec.get("profile_updates", -1)) != want_pu:
            grid_bad.append([rid, "status_or_profile_updates"])
        if rec.get("checkpoint") != row["checkpoint"] or rec.get("checkpoint_sha256") != row["checkpoint_sha256"]:
            grid_bad.append([rid, "record_mismatch"])
    check("run_grid_and_records", len(grid_bad) == 0, f"runs={len(runs)} bad={grid_bad[:5]}")

    qual_bad, diag_bad, max_diff, max_diag = [], [], 0.0, 0.0
    x_val = embed(data["raw_validation"], width)
    for row in runs:
        rid = row["run_id"]
        rec = records.get(rid)
        if rec is None:
            qual_bad.append([rid, "no_record"]); continue
        ckpt = ARCHIVE / rec["checkpoint"]
        if not ckpt.is_file() or raw_hash(ckpt) != rec["checkpoint_sha256"]:
            qual_bad.append([rid, "hash"]); continue
        d = np.load(ckpt, allow_pickle=False)
        w, c = np.asarray(d["w"], dtype=np.float64), np.asarray(d["c"], dtype=np.float64)
        fam = rec["family"]
        ytr, yva, yte = data[f"{fam}_train"], data[f"{fam}_validation"], data[f"{fam}_test"]
        invvar = 1.0 / ytr.var(axis=0, ddof=0)
        val_n = nmse_outputs(kernel_forward(x_val, w, c, horizon, "A2"), yva, invvar, active)
        test_n = nmse_outputs(kernel_forward(embed(data["raw_test"], width), w, c, horizon, "A2"), yte, invvar, active)
        diff = max(float(np.max(np.abs(val_n - np.array(rec["final_val_nmse"])))),
                   float(np.max(np.abs(test_n - np.array(rec["final_test_nmse"])))))
        max_diff = max(max_diff, diff)
        if diff > 1e-10 or bool(np.all(val_n <= gate)) != bool(rec["final_val_pass"]) or bool(np.all(test_n <= gate)) != bool(rec["final_test_pass"]):
            qual_bad.append([rid, diff])
        if (row["final_val_pass"] != str(bool(rec["final_val_pass"]))
                or row["final_test_pass"] != str(bool(rec["final_test_pass"]))
                or abs(float(row["final_test_mean"]) - float(rec["final_test_mean"])) > 1e-15):
            qual_bad.append([rid, "csv_mismatch"])
        wgt, unw, pl1, wl1 = diagnostics(x_val, yva, invvar, active, horizon, w, c)
        ddiff = max(abs(wgt - float(rec["weighted_coeff_rms"])), abs(unw - float(rec["unweighted_coeff_rms"])),
                    abs(pl1 - float(rec["mean_pairwise_profile_l1"])), abs(wl1 - float(rec["w_l1_mass"])))
        max_diag = max(max_diag, ddiff)
        if ddiff > 1e-10:
            diag_bad.append([rid, ddiff])
        if (abs(float(row["weighted_coeff_rms"]) - float(rec["weighted_coeff_rms"])) > 1e-15
                or abs(float(row["w_l1_mass"]) - float(rec["w_l1_mass"])) > 1e-15):
            diag_bad.append([rid, "csv_diag_mismatch"])
    check("final_quality_replay", len(qual_bad) == 0 and max_diff <= 1e-10,
          f"max_abs_diff={max_diff:.3e} bad={qual_bad[:5]}")
    check("final_diagnostics_replay", len(diag_bad) == 0 and max_diag <= 1e-10,
          f"max_abs_diff={max_diag:.3e} bad={diag_bad[:5]}")

    per_arm = {}
    for arm in config["arms"]:
        rs = [records[r["run_id"]] for r in runs if r["arm"] == arm]
        per_arm[arm] = {
            "n": len(rs),
            "final_val_pass_count": int(sum(1 for r in rs if r["final_val_pass"])),
            "final_test_pass_count": int(sum(1 for r in rs if r["final_test_pass"])),
            "median_final_mean_test_nmse": float(statistics.median([r["final_test_mean"] for r in rs])),
            "median_weighted_coeff_rms": float(statistics.median([r["weighted_coeff_rms"] for r in rs])),
            "median_unweighted_coeff_rms": float(statistics.median([r["unweighted_coeff_rms"] for r in rs])),
            "median_mean_pairwise_profile_l1": float(statistics.median([r["mean_pairwise_profile_l1"] for r in rs])),
            "median_w_l1_mass": float(statistics.median([r["w_l1_mass"] for r in rs])),
            "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
        }
    base, ca, mo = per_arm["BASELINE"], per_arm["CAUSAL_AGG"], per_arm["MOVE_COST"]
    h04 = bool(ca["final_test_pass_count"] >= base["final_test_pass_count"] and ca["median_weighted_coeff_rms"] < base["median_weighted_coeff_rms"])
    h06 = bool(mo["final_test_pass_count"] >= base["final_test_pass_count"] and mo["median_w_l1_mass"] < base["median_w_l1_mass"])
    v04 = "H04_CAUSAL_AGGREGATION_SUPPORTED" if h04 else "H04_CAUSAL_AGGREGATION_NOT_SUPPORTED"
    v06 = "H06_WIRING_PROXY_REDUCED" if h06 else "H06_WIRING_PROXY_NOT_REDUCED"
    ana_bad = []
    for arm in config["arms"]:
        for k in ("n", "final_val_pass_count", "final_test_pass_count", "median_final_mean_test_nmse",
                  "median_weighted_coeff_rms", "median_unweighted_coeff_rms",
                  "median_mean_pairwise_profile_l1", "median_w_l1_mass", "median_cpu_seconds"):
            if abs(float(per_arm[arm][k]) - float(analysis["per_arm"][arm][k])) > 1e-12 * max(1.0, abs(float(per_arm[arm][k]))):
                ana_bad.append([arm, k])
    if (analysis["h04_verdict"] != v04 or analysis["h06_proxy_verdict"] != v06
            or analysis["new_learning_attempts"] != 48 or analysis["prior_learning_attempts"] != 1280
            or analysis["cumulative_learning_attempts"] != 1328 or analysis["global_learning_run_cap"] != 2000):
        ana_bad.append("verdict_or_ledger")
    check("analysis_verdict_and_ledger_recomputed", len(ana_bad) == 0,
          f"h04={v04} h06_proxy={v06} bad={ana_bad[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks),
          f"prior_checks={len(checks)} passed={sum(c['pass'] for c in checks)}")

    report = {"study": "ARC-AOS", "version": "h04_h06_aggregation_cost_v1",
              "kind": "independent_verification",
              "pass": all(c["pass"] for c in checks),
              "checks_passed": sum(c["pass"] for c in checks), "checks_total": len(checks),
              "checks": checks, "h04_verdict": v04, "h06_proxy_verdict": v06,
              "new_learning_attempts": 48}
    (EXP_OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
