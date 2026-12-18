"""Zero-learning W0 alignment analysis over existing JOINT_10K records (h06_init_alignment_v1)."""
from __future__ import annotations
import hashlib, json, math, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
OUT = ROOT / "experiments" / "h06_init_alignment_v1"
CONFIG = ROOT / "configs" / "h06_init_alignment_v1.json"
SRC = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_seed_variance_v2")) / "records"
FEATURES = (
    "readout_row_norm", "input_col_norm", "readout_input_1hop",
    "readout_input_2hop", "readout_taskchan", "min_angle_readout_vs_input",
)


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def w0_from_seed(seed, width):
    rng = np.random.default_rng(int(seed))
    q, r = np.linalg.qr(rng.normal(size=(width, width)))
    return q * np.where(np.diag(r) >= 0, 1.0, -1.0)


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


def alignment_features(w0):
    read_rows = w0[12:14, :]
    in_cols = w0[:, 0:2]
    in5_cols = w0[:, 0:5]
    ua = np.linalg.svd(read_rows, full_matrices=False)[2]
    ub = np.linalg.svd(in5_cols, full_matrices=False)[0]
    sv = np.linalg.svd(ua @ ub, compute_uv=False)
    min_angle = float(math.degrees(math.acos(max(min(float(sv.min()), 1.0), -1.0))))
    return {
        "readout_row_norm": float(np.linalg.norm(read_rows)),
        "input_col_norm": float(np.linalg.norm(in_cols)),
        "readout_input_1hop": float(np.linalg.norm(read_rows @ in_cols)),
        "readout_input_2hop": float(np.linalg.norm(read_rows @ w0 @ in_cols)),
        "readout_taskchan": float(np.linalg.norm(read_rows @ w0[:, 2:5])),
        "min_angle_readout_vs_input": min_angle,
    }


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    width = int(cfg["width"])
    paths = sorted(SRC.glob("*.json"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    if len(records) != int(cfg["expected_source_records"]):
        raise SystemExit(f"expected {cfg['expected_source_records']} source records, got {len(records)}")
    rows = []
    for r in records:
        seed = int(r["seed"])
        w0 = w0_from_seed(seed, width)
        feats = alignment_features(w0)
        rows.append({"seed": seed, "combined": float(r["final_combined_test_mean"]), "features": feats})
    combined = [x["combined"] for x in rows]
    rhos = {f: spearman([x["features"][f] for x in rows], combined) for f in FEATURES}
    best_feature = max(rhos, key=lambda k: abs(rhos[k]))
    best_abs_rho = abs(rhos[best_feature])
    supported = bool(best_abs_rho >= 0.7)
    analysis = {
        "study": "ARC-AOS", "version": "h06_init_alignment_v1", "kind": "zero_learning_init_alignment",
        "source_records": [p.name for p in paths],
        "source_record_sha256": {p.name: raw_hash(p) for p in paths},
        "width": width, "n": len(rows),
        "rows": rows,
        "spearman_feature_vs_combined": rhos,
        "best_feature": best_feature, "best_abs_rho": best_abs_rho,
        "criteria": {"predictive": supported},
        "verdict": "H06_INIT_ALIGNMENT_PREDICTIVE_EXPLORATORY" if supported else "H06_INIT_ALIGNMENT_NOT_PREDICTIVE_EXPLORATORY",
        "new_learning_attempts": 0, "prior_learning_attempts": 3203, "cumulative_learning_attempts": 3203,
        "limits": "n=20 records from one task family and one width; reconstructed W0 assumes the standard QR init; descriptive only, no causal intervention; zero-learning reanalysis; broad H06/R05/R12/H16/final targets NOT_VERIFIED.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    files = [
        "research/adaptive_self_organization/preregistration/H06_INIT_ALIGNMENT_V1.md",
        "research/adaptive_self_organization/src/h06ia_runner.py",
        "research/adaptive_self_organization/src/h06ia_verify.py",
    ]
    manifest = {
        "study": "ARC-AOS", "version": "h06_init_alignment_v1", "stage": "zero_learning_reanalysis",
        "purpose": "W0 alignment with task input/readout directions vs recorded outcome",
        "new_learning_attempts": 0, "prior_learning_attempts": 3203, "cumulative_learning_attempts": 3203,
        "repository_text_files": {rel: {"sha256": text_hash(REPO / rel), "bytes": (REPO / rel).stat().st_size} for rel in files},
        "source_records": {p.name: raw_hash(p) for p in paths},
    }
    (OUT / "h06ia_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"spearman": rhos, "best": [best_feature, best_abs_rho], "verdict": analysis["verdict"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
