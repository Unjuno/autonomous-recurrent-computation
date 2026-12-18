"""Independent verifier for h06_init_alignment_v1 (zero-learning W0 alignment reanalysis)."""
from __future__ import annotations
import hashlib, json, math, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
OUT = ROOT / "experiments" / "h06_init_alignment_v1"
MAN = OUT / "h06ia_manifest.json"
SRC = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_seed_variance_v2")) / "records"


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
        # average ties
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
    man = json.loads(MAN.read_text(encoding="utf-8"))
    ana = json.loads((OUT / "analysis.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "configs" / "h06_init_alignment_v1.json").read_text(encoding="utf-8"))
    checks = []

    def check(n, ok, d):
        checks.append({"name": n, "pass": bool(ok), "detail": d})

    bad = [rel for rel, info in man["repository_text_files"].items() if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    check("repository_text_manifest_hashes", len(bad) == 0, f"files={len(man['repository_text_files'])} bad={bad}")
    src_bad = [n for n, h in man["source_records"].items() if not (SRC / n).is_file() or raw_hash(SRC / n) != h]
    check("source_record_hashes", len(src_bad) == 0 and len(man["source_records"]) == 20, f"records={len(man['source_records'])} bad={src_bad}")
    width = int(cfg["width"])
    paths = sorted(SRC.glob("*.json"))
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    seeds = [int(r["seed"]) for r in recs]
    combined = [float(r["final_combined_test_mean"]) for r in recs]
    w0s = [orth_init(s, width) for s in seeds]
    feat_calc = {}
    feat_calc["readout_row_norm"] = [float(np.linalg.norm(w[12:14, :])) for w in w0s]
    feat_calc["input_col_norm"] = [float(np.linalg.norm(w[:, 0:2])) for w in w0s]
    feat_calc["readout_input_1hop"] = [float(np.linalg.norm(w[12:14, :] @ w[:, 0:2])) for w in w0s]
    feat_calc["readout_input_2hop"] = [float(np.linalg.norm(w[12:14, :] @ w @ w[:, 0:2])) for w in w0s]
    feat_calc["readout_taskchan"] = [float(np.linalg.norm(w[12:14, :] @ w[:, 2:5])) for w in w0s]
    angles = []
    for w in w0s:
        ua = np.linalg.svd(w[12:14, :], full_matrices=False)[2]
        ub = np.linalg.svd(w[:, 0:5], full_matrices=False)[0]
        sv = np.linalg.svd(ua @ ub, compute_uv=False)
        angles.append(float(math.degrees(math.acos(max(min(float(sv.min()), 1.0), -1.0)))))
    feat_calc["min_angle_readout_vs_input"] = angles
    rhos = {k: rho(v, combined) for k, v in feat_calc.items()}
    best = max(rhos, key=lambda k: abs(rhos[k]))
    best_abs = abs(rhos[best])
    ana_rhos = {k: float(v) for k, v in ana["spearman_feature_vs_combined"].items()}
    diffs = {k: abs(rhos[k] - ana_rhos.get(k, float("nan"))) for k in rhos}
    check("spearman_recomputed", max(diffs.values()) <= 1e-9 and ana["best_feature"] == best and abs(float(ana["best_abs_rho"]) - best_abs) <= 1e-9, f"max_diff={max(diffs.values()):.3e} best={best}")
    expected_verdict = "H06_INIT_ALIGNMENT_PREDICTIVE_EXPLORATORY" if best_abs >= 0.7 else "H06_INIT_ALIGNMENT_NOT_PREDICTIVE_EXPLORATORY"
    check("verdict_consistent", ana["verdict"] == expected_verdict and ana["criteria"] == {"predictive": bool(best_abs >= 0.7)}, f"verdict={ana['verdict']}")
    check("ledger_zero_new_learning", ana["new_learning_attempts"] == 0 and ana["cumulative_learning_attempts"] == 3203, "new=0 cumulative=3203")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h06_init_alignment_v1", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdict": ana["verdict"],
        "best_feature": best, "best_abs_rho": best_abs, "new_learning_attempts": 0,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
