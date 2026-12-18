"""Independent verifier for h06_init_gradient_v1 (zero-learning W0 task-gradient geometry)."""
from __future__ import annotations
import hashlib, json, math, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
OUT = ROOT / "experiments" / "h06_init_gradient_v1"
MAN = OUT / "h06ig_manifest.json"
SRC_ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_seed_variance_v2"))
SRC = SRC_ARCH / "records"


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def orth_init(seed, width):
    g = np.random.default_rng(seed)
    q, r = np.linalg.qr(g.normal(size=(width, width)))
    return q * np.where(np.diag(r) >= 0, 1, -1)


def rho(xs, ys):
    def rank(v):
        s = np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(float)
        out = s.copy()
        vals = np.asarray(v)
        for u in np.unique(vals):
            idx = np.where(vals == u)[0]
            if len(idx) > 1:
                out[idx] = np.mean(s[idx])
        return out

    rx, ry = rank(xs), rank(ys)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = math.sqrt(float((rx * rx).sum()) * float((ry * ry).sum()))
    return float((rx * ry).sum() / den) if den > 0 else 0.0


def main():
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.model_kernel_v1 import loss_grad as kernel_loss_grad

    man = json.loads(MAN.read_text(encoding="utf-8"))
    ana = json.loads((OUT / "analysis.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "configs" / "h06_init_gradient_v1.json").read_text(encoding="utf-8"))
    checks = []

    def check(n, ok, d):
        checks.append({"name": n, "pass": bool(ok), "detail": d})

    bad = [rel for rel, info in man["repository_text_files"].items() if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    check("repository_text_manifest_hashes", len(bad) == 0, f"files={len(man['repository_text_files'])} bad={bad}")
    src_bad = [n for n, h in man["source_records"].items() if not (SRC / n).is_file() or raw_hash(SRC / n) != h]
    check("source_record_hashes", len(src_bad) == 0 and len(man["source_records"]) == 20, f"records={len(man['source_records'])} bad={src_bad}")
    width = int(cfg["width"])
    data = dict(np.load(SRC_ARCH / "data" / "h06sv_dataset.npz", allow_pickle=False))
    c0 = np.zeros((width, 8))
    def emb(tid):
        x = np.zeros((len(data["raw_train"]), width))
        x[:, 0] = 0.5 * data["raw_train"][:, 0]
        x[:, 1] = 0.5 * data["raw_train"][:, 1]
        x[:, 2 + tid] = 0.5
        return x
    xA, xB = emb(0), emb(1)
    yA, yB = data["taskA_train"], data["taskB_train"]
    invA = 1.0 / yA.var(axis=0, ddof=0)
    invB = 1.0 / yB.var(axis=0, ddof=0)
    paths = sorted(SRC.glob("*.json"))
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    combined = [float(r["final_combined_test_mean"]) for r in recs]
    vals = {k: [] for k in ("grad_norm_A", "grad_norm_B", "cos_AB", "min_angle_gA_gB", "readout_frac_A", "readout_frac_B", "input_frac_A", "input_frac_B")}
    for r in recs:
        w0 = orth_init(int(r["seed"]), width)
        _, gA, _ = kernel_loss_grad(xA, yA, w0, c0, 6, (1, 3, 5), invA, "A2", compute_grad_c=True)
        _, gB, _ = kernel_loss_grad(xB, yB, w0, c0, 6, (1, 3, 5), invB, "A2", compute_grad_c=True)
        nA, nB = float(np.linalg.norm(gA)), float(np.linalg.norm(gB))
        vals["grad_norm_A"].append(nA)
        vals["grad_norm_B"].append(nB)
        vals["cos_AB"].append(float(np.dot(gA.ravel(), gB.ravel()) / (nA * nB + 1e-12)))
        ua = np.linalg.svd(gA, full_matrices=False)[0][:, :4]
        ub = np.linalg.svd(gB, full_matrices=False)[0][:, :4]
        sv = np.linalg.svd(ua.T @ ub, compute_uv=False)
        vals["min_angle_gA_gB"].append(float(math.degrees(math.acos(max(min(float(sv.min()), 1.0), -1.0)))))
        read, inp = w0[12:14, :], w0[:, 0:2]
        vals["readout_frac_A"].append(float(np.linalg.norm(read @ gA) / (nA + 1e-12)))
        vals["readout_frac_B"].append(float(np.linalg.norm(read @ gB) / (nB + 1e-12)))
        vals["input_frac_A"].append(float(np.linalg.norm(gA @ inp) / (nA + 1e-12)))
        vals["input_frac_B"].append(float(np.linalg.norm(gB @ inp) / (nB + 1e-12)))
    rhos = {k: rho(v, combined) for k, v in vals.items()}
    best = max(rhos, key=lambda k: abs(rhos[k]))
    best_abs = abs(rhos[best])
    ana_rhos = {k: float(v) for k, v in ana["spearman_feature_vs_combined"].items()}
    diffs = {k: abs(rhos[k] - ana_rhos.get(k, float("nan"))) for k in rhos}
    check("spearman_recomputed", max(diffs.values()) <= 1e-9 and ana["best_feature"] == best and abs(float(ana["best_abs_rho"]) - best_abs) <= 1e-9, f"max_diff={max(diffs.values()):.3e} best={best}")
    expected_verdict = "H06_INIT_GRADIENT_PREDICTIVE_EXPLORATORY" if best_abs >= 0.7 else "H06_INIT_GRADIENT_NOT_PREDICTIVE_EXPLORATORY"
    check("verdict_consistent", ana["verdict"] == expected_verdict and ana["criteria"] == {"predictive": bool(best_abs >= 0.7)}, f"verdict={ana['verdict']}")
    check("ledger_zero_new_learning", ana["new_learning_attempts"] == 0 and ana["cumulative_learning_attempts"] == 3203, "new=0 cumulative=3203")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h06_init_gradient_v1", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdict": ana["verdict"],
        "best_feature": best, "best_abs_rho": best_abs, "new_learning_attempts": 0,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
