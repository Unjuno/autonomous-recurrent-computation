"""Zero-learning multivariate predictor over v17 diagnostics (h06_mv_predictor_v1)."""
from __future__ import annotations
import hashlib, json, math, os
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
OUT = ROOT / "experiments" / "h06_mv_predictor_v1"
SRC = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_finer_diagnostics_v1")) / "records"
FEATURE_NAMES = (
    "cos_500", "cos_1000", "cos_mean_early", "valA_1000", "valB_1000", "val_ratio_1000",
    "loss_max_1000", "loss_var_1000", "loss_spike_timing_1000", "loss_autocorr_1000",
    "loss_final_slope", "min_angle_500", "min_angle_1000", "proj_500", "proj_1000",
    "sharp_500", "sharp_1000",
)
LAMBDA = 1.0


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def features(r):
    pts = {int(p["step"]): p for p in r["trajectory"]}
    early = [p for p in r["trajectory"] if int(p["step"]) <= 1000]
    ls = np.array(r["loss_series"][:1000], dtype=float)
    last = np.array(r["loss_series"][-500:], dtype=float)
    ac = float(np.corrcoef(ls[:-1], ls[1:])[0, 1]) if ls.std() > 0 else 0.0
    return {
        "cos_500": float(pts[500]["cos_AB"]),
        "cos_1000": float(pts[1000]["cos_AB"]),
        "cos_mean_early": float(np.mean([float(p["cos_AB"]) for p in early])),
        "valA_1000": float(pts[1000]["val_A"]),
        "valB_1000": float(pts[1000]["val_B"]),
        "val_ratio_1000": float(pts[1000]["val_B"]) / max(float(pts[1000]["val_A"]), 1e-12),
        "loss_max_1000": float(ls.max()),
        "loss_var_1000": float(ls.var()),
        "loss_spike_timing_1000": float(int(np.argmax(ls))),
        "loss_autocorr_1000": ac,
        "loss_final_slope": float(np.polyfit(np.arange(len(last)), last, 1)[0]),
        "min_angle_500": float(min(pts[500]["principal_angles_deg"])),
        "min_angle_1000": float(min(pts[1000]["principal_angles_deg"])),
        "proj_500": float(pts[500]["proj_B_on_UA4"]),
        "proj_1000": float(pts[1000]["proj_B_on_UA4"]),
        "sharp_500": float(pts[500]["sharpness"]),
        "sharp_1000": float(pts[1000]["sharpness"]),
    }


def spearman(xs, ys):
    def ranks(v):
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
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return float(num / den) if den > 0 else 0.0


def main():
    record_paths = sorted(SRC.glob("*.json"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in record_paths]
    if len(records) != 10:
        raise SystemExit(f"expected 10 source records, got {len(records)}")
    feats = [features(r) for r in records]
    X = np.array([[f[k] for k in FEATURE_NAMES] for f in feats], dtype=np.float64)
    y = np.array([float(r["final_combined_test_mean"]) for r in records], dtype=np.float64)
    n, d = X.shape
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - mu) / sd
    preds = []
    for i in range(n):
        mask = [j for j in range(n) if j != i]
        Xt, yt = Z[mask], y[mask]
        xm, ym = Xt.mean(axis=0), float(yt.mean())
        Xc = Xt - xm
        beta = np.linalg.solve(Xc.T @ Xc + LAMBDA * np.eye(d), Xc.T @ (yt - ym))
        preds.append(float(ym + (Z[i] - xm) @ beta))
    preds = np.array(preds)
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    rho = spearman(preds.tolist(), y.tolist())
    univariate = {k: spearman([f[k] for f in feats], y.tolist()) for k in FEATURE_NAMES}
    supported = bool(rho >= 0.7 and r2 > 0.0)
    analysis = {
        "study": "ARC-AOS", "version": "h06_mv_predictor_v1", "kind": "zero_learning_multivariate_predictor",
        "source_records": [p.name for p in record_paths],
        "source_record_sha256": {p.name: raw_hash(p) for p in record_paths},
        "feature_names": list(FEATURE_NAMES), "lambda": LAMBDA, "n": n, "d": d,
        "targets_combined_test_error": y.tolist(),
        "loo_predictions": preds.tolist(),
        "loo_spearman": rho, "loo_r2": r2,
        "univariate_spearman": univariate,
        "criteria": {"spearman_ge_0.7": bool(rho >= 0.7), "r2_gt_0": bool(r2 > 0.0), "supported": supported},
        "verdict": "H06_MV_PREDICTOR_SUPPORTED_EXPLORATORY" if supported else "H06_MV_PREDICTOR_NOT_SUPPORTED_EXPLORATORY",
        "new_learning_attempts": 0, "prior_learning_attempts": 2780, "cumulative_learning_attempts": 2780,
        "limits": "n=10 samples,17 correlated features,one ridge lambda,one study's records; LOO on n=10 is high variance; exploratory only; no new circuit evidence; broad H06/R05/R12/H16/final targets NOT_VERIFIED.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    manifest_files = [
        "research/adaptive_self_organization/preregistration/H06_MULTIVARIATE_PREDICTOR_V1.md",
        "research/adaptive_self_organization/src/h06mv_runner.py",
        "research/adaptive_self_organization/src/h06mv_verify.py",
    ]
    manifest = {
        "study": "ARC-AOS", "version": "h06_mv_predictor_v1", "stage": "zero_learning_reanalysis",
        "purpose": "Multivariate LOO predictor over v17 recorded diagnostics",
        "new_learning_attempts": 0, "prior_learning_attempts": 2780, "cumulative_learning_attempts": 2780,
        "repository_text_files": {rel: {"sha256": text_hash(REPO / rel), "bytes": (REPO / rel).stat().st_size} for rel in manifest_files},
        "source_records": {p.name: raw_hash(p) for p in record_paths},
    }
    (OUT / "h06mv_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"loo_spearman": rho, "loo_r2": r2, "criteria": analysis["criteria"], "verdict": analysis["verdict"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
