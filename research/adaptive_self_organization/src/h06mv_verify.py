"""Independent verifier for h06_mv_predictor_v1 (zero-learning reanalysis)."""
from __future__ import annotations
import hashlib, json, math, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
OUT = ROOT / "experiments" / "h06_mv_predictor_v1"
MAN = OUT / "h06mv_manifest.json"
SRC = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_finer_diagnostics_v1")) / "records"
FEATURE_NAMES = (
    "cos_500", "cos_1000", "cos_mean_early", "valA_1000", "valB_1000", "val_ratio_1000",
    "loss_max_1000", "loss_var_1000", "loss_spike_timing_1000", "loss_autocorr_1000",
    "loss_final_slope", "min_angle_500", "min_angle_1000", "proj_500", "proj_1000",
    "sharp_500", "sharp_1000",
)


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def feature_vector(r):
    pts = {int(p["step"]): p for p in r["trajectory"]}
    early = [p for p in r["trajectory"] if int(p["step"]) <= 1000]
    first = np.asarray(r["loss_series"][:1000], dtype=float)
    tail = np.asarray(r["loss_series"][-500:], dtype=float)
    if first.std() > 0:
        ac = float(np.corrcoef(first[:-1], first[1:])[0, 1])
    else:
        ac = 0.0
    vals = {
        "cos_500": pts[500]["cos_AB"], "cos_1000": pts[1000]["cos_AB"],
        "cos_mean_early": float(np.mean([p["cos_AB"] for p in early])),
        "valA_1000": pts[1000]["val_A"], "valB_1000": pts[1000]["val_B"],
        "val_ratio_1000": float(pts[1000]["val_B"]) / max(float(pts[1000]["val_A"]), 1e-12),
        "loss_max_1000": float(first.max()), "loss_var_1000": float(first.var()),
        "loss_spike_timing_1000": float(int(first.argmax())), "loss_autocorr_1000": ac,
        "loss_final_slope": float(np.polyfit(np.arange(len(tail)), tail, 1)[0]),
        "min_angle_500": float(min(pts[500]["principal_angles_deg"])),
        "min_angle_1000": float(min(pts[1000]["principal_angles_deg"])),
        "proj_500": pts[500]["proj_B_on_UA4"], "proj_1000": pts[1000]["proj_B_on_UA4"],
        "sharp_500": pts[500]["sharpness"], "sharp_1000": pts[1000]["sharpness"],
    }
    return {k: float(vals[k]) for k in FEATURE_NAMES}


def rankdata(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    rk = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            rk[order[k]] = avg
        i = j + 1
    return rk


def spearman(xs, ys):
    rx, ry = rankdata(list(xs)), rankdata(list(ys))
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return float(num / den) if den > 0 else 0.0


def main():
    man = json.loads(MAN.read_text(encoding="utf-8"))
    ana = json.loads((OUT / "analysis.json").read_text(encoding="utf-8"))
    checks = []

    def check(n, ok, d):
        checks.append({"name": n, "pass": bool(ok), "detail": d})

    bad = [rel for rel, info in man["repository_text_files"].items() if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    check("repository_text_manifest_hashes", len(bad) == 0, f"files={len(man['repository_text_files'])} bad={bad}")
    src_bad = [name for name, sha in man["source_records"].items() if not (SRC / name).is_file() or raw_hash(SRC / name) != sha]
    check("source_record_hashes", len(src_bad) == 0 and len(man["source_records"]) == 10, f"records={len(man['source_records'])} bad={src_bad}")
    paths = sorted(SRC.glob("*.json"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    X = np.array([[feature_vector(r)[k] for k in FEATURE_NAMES] for r in records], dtype=np.float64)
    y = np.array([float(r["final_combined_test_mean"]) for r in records], dtype=np.float64)
    n, d = X.shape
    mu, sd = X.mean(axis=0), np.where(X.std(axis=0) > 0, X.std(axis=0), 1.0)
    Z = (X - mu) / sd
    lam = float(ana["lambda"])
    preds = np.zeros(n)
    for i in range(n):
        idx = np.array([j for j in range(n) if j != i])
        Xt, yt = Z[idx], y[idx]
        xm, ym = Xt.mean(axis=0), yt.mean()
        beta = np.linalg.solve((Xt - xm).T @ (Xt - xm) + lam * np.eye(d), (Xt - xm).T @ (yt - ym))
        preds[i] = ym + float((Z[i] - xm) @ beta)
    r2 = 1.0 - float(np.sum((y - preds) ** 2)) / float(np.sum((y - y.mean()) ** 2))
    rho = spearman(preds.tolist(), y.tolist())
    uni = {k: spearman([feature_vector(r)[k] for r in records], y.tolist()) for k in FEATURE_NAMES}
    supported = bool(rho >= 0.7 and r2 > 0.0)
    vb = []
    if ana["targets_combined_test_error"] != y.tolist():
        vb.append("targets")
    if np.max(np.abs(np.array(ana["loo_predictions"]) - preds)) > 1e-9:
        vb.append("predictions")
    if abs(float(ana["loo_spearman"]) - rho) > 1e-9 or abs(float(ana["loo_r2"]) - r2) > 1e-9:
        vb.append("metrics")
    if {k: float(v) for k, v in ana["univariate_spearman"].items()} != uni:
        vb.append("univariate")
    if ana["criteria"] != {"spearman_ge_0.7": bool(rho >= 0.7), "r2_gt_0": bool(r2 > 0.0), "supported": supported}:
        vb.append("criteria")
    if ana["verdict"] != ("H06_MV_PREDICTOR_SUPPORTED_EXPLORATORY" if supported else "H06_MV_PREDICTOR_NOT_SUPPORTED_EXPLORATORY"):
        vb.append("verdict")
    check("analysis_recomputed", len(vb) == 0, f"verdict={ana['verdict']} rho={rho:.4f} r2={r2:.4f} bad={vb}")
    if ana["new_learning_attempts"] != 0 or ana["prior_learning_attempts"] != 2780 or ana["cumulative_learning_attempts"] != 2780:
        vb.append("ledger")
    check("ledger_zero_new_learning", ana["new_learning_attempts"] == 0 and ana["cumulative_learning_attempts"] == 2780, "new=0 cumulative=2780")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h06_mv_predictor_v1", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdict": ana["verdict"],
        "loo_spearman": rho, "loo_r2": r2, "new_learning_attempts": 0,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
