"""Zero-learning W0 task-gradient geometry analysis over existing JOINT_10K records (h06_init_gradient_v1)."""
from __future__ import annotations
import hashlib, json, math, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
OUT = ROOT / "experiments" / "h06_init_gradient_v1"
CONFIG = ROOT / "configs" / "h06_init_gradient_v1.json"
SRC_ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_seed_variance_v2"))
SRC = SRC_ARCH / "records"
FEATURES = (
    "grad_norm_A", "grad_norm_B", "cos_AB", "min_angle_gA_gB",
    "readout_frac_A", "readout_frac_B", "input_frac_A", "input_frac_B",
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


def embed(raw, width, tid):
    x = np.zeros((len(raw), width))
    x[:, 0] = 0.5 * raw[:, 0]
    x[:, 1] = 0.5 * raw[:, 1]
    x[:, 2 + tid] = 0.5
    return x


def main():
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.model_kernel_v1 import loss_grad as kernel_loss_grad

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    width = int(cfg["width"])
    data = dict(np.load(SRC_ARCH / "data" / "h06sv_dataset.npz", allow_pickle=False))
    c0 = np.zeros((width, 8), dtype=np.float64)
    xA = embed(data["raw_train"], width, 0)
    xB = embed(data["raw_train"], width, 1)
    yA, yB = data["taskA_train"], data["taskB_train"]
    invA = 1.0 / yA.var(axis=0, ddof=0)
    invB = 1.0 / yB.var(axis=0, ddof=0)
    paths = sorted(SRC.glob("*.json"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    if len(records) != int(cfg["expected_source_records"]):
        raise SystemExit("source record count mismatch")
    rows = []
    for r in records:
        seed = int(r["seed"])
        w0 = w0_from_seed(seed, width)
        _, gA, _ = kernel_loss_grad(xA, yA, w0, c0, 6, (1, 3, 5), invA, "A2", compute_grad_c=True)
        _, gB, _ = kernel_loss_grad(xB, yB, w0, c0, 6, (1, 3, 5), invB, "A2", compute_grad_c=True)
        nA, nB = float(np.linalg.norm(gA)), float(np.linalg.norm(gB))
        cos_ab = float(np.dot(gA.ravel(), gB.ravel()) / (nA * nB + 1e-12))
        ua = np.linalg.svd(gA, full_matrices=False)[0][:, :4]
        ub = np.linalg.svd(gB, full_matrices=False)[0][:, :4]
        sv = np.linalg.svd(ua.T @ ub, compute_uv=False)
        min_angle = float(math.degrees(math.acos(max(min(float(sv.min()), 1.0), -1.0))))
        read = w0[12:14, :]
        inp = w0[:, 0:2]
        feats = {
            "grad_norm_A": nA, "grad_norm_B": nB, "cos_AB": cos_ab, "min_angle_gA_gB": min_angle,
            "readout_frac_A": float(np.linalg.norm(read @ gA) / (nA + 1e-12)),
            "readout_frac_B": float(np.linalg.norm(read @ gB) / (nB + 1e-12)),
            "input_frac_A": float(np.linalg.norm(gA @ inp) / (nA + 1e-12)),
            "input_frac_B": float(np.linalg.norm(gB @ inp) / (nB + 1e-12)),
        }
        rows.append({"seed": seed, "combined": float(r["final_combined_test_mean"]), "features": feats})
    combined = [x["combined"] for x in rows]
    rhos = {f: spearman([x["features"][f] for x in rows], combined) for f in FEATURES}
    best_feature = max(rhos, key=lambda k: abs(rhos[k]))
    best_abs_rho = abs(rhos[best_feature])
    supported = bool(best_abs_rho >= 0.7)
    analysis = {
        "study": "ARC-AOS", "version": "h06_init_gradient_v1", "kind": "zero_learning_init_gradient_geometry",
        "source_records": [p.name for p in paths],
        "source_record_sha256": {p.name: raw_hash(p) for p in paths},
        "source_dataset_sha256": raw_hash(SRC_ARCH / "data" / "h06sv_dataset.npz"),
        "width": width, "n": len(rows), "rows": rows,
        "spearman_feature_vs_combined": rhos,
        "best_feature": best_feature, "best_abs_rho": best_abs_rho,
        "criteria": {"predictive": supported},
        "verdict": "H06_INIT_GRADIENT_PREDICTIVE_EXPLORATORY" if supported else "H06_INIT_GRADIENT_NOT_PREDICTIVE_EXPLORATORY",
        "new_learning_attempts": 0, "prior_learning_attempts": 3203, "cumulative_learning_attempts": 3203,
        "limits": "n=20 records, one task family and width; reconstructed W0 assumes the standard QR init; c=0; descriptive only, no causal intervention; zero-learning reanalysis; broad H06/R05/R12/H16/final targets NOT_VERIFIED.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    files = [
        "research/adaptive_self_organization/preregistration/H06_INIT_GRADIENT_V1.md",
        "research/adaptive_self_organization/src/h06ig_runner.py",
        "research/adaptive_self_organization/src/h06ig_verify.py",
    ]
    manifest = {
        "study": "ARC-AOS", "version": "h06_init_gradient_v1", "stage": "zero_learning_reanalysis",
        "purpose": "W0 task-gradient geometry vs recorded outcome",
        "new_learning_attempts": 0, "prior_learning_attempts": 3203, "cumulative_learning_attempts": 3203,
        "repository_text_files": {rel: {"sha256": text_hash(REPO / rel), "bytes": (REPO / rel).stat().st_size} for rel in files},
        "source_records": {p.name: raw_hash(p) for p in paths},
    }
    (OUT / "h06ig_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"spearman": rhos, "best": [best_feature, best_abs_rho], "verdict": analysis["verdict"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
