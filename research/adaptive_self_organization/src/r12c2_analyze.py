"""Zero-learning R12 circuit-level cumulative reuse analysis v2."""
from __future__ import annotations
import hashlib, json, os, statistics, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.model_kernel_v1 import READ, SQRT2, _finite_computation, _index_base, _interval_data, _phi0_value, _poly_coeffs  # noqa: E402
EXP_OUT = ROOT / "experiments" / "r12_circuit_reuse_v2"
CONFIG = ROOT / "configs" / "r12_circuit_reuse_v2.json"
MANIFEST = EXP_OUT / "r12c2_manifest.json"
SOURCE_ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_partial_sharing_v2"))
SOURCE_ARCHIVE_MANIFEST = ROOT / "experiments" / "h06_partial_sharing_v2" / "archive_manifest.csv"
TASKS = ("taskA", "taskB")
HIDDEN = list(range(12))


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def embed(raw, width, task_id):
    x = np.zeros((len(raw), width), dtype=np.float64)
    x[:, 0] = 0.5 * raw[:, 0]
    x[:, 1] = 0.5 * raw[:, 1]
    x[:, 2 + task_id] = 0.5
    return x


def nmse(pred, target, inv, active):
    r = pred[:, list(active)] - target
    return np.mean(r * r, axis=0) * inv


def forward_intervene(x, w, c, horizon, neuron_ablate=None):
    c0f, c1f, c2f, c3f = _poly_coeffs(c)
    base = _index_base(x.shape[1], c.shape[0])
    out = np.empty((len(x), horizon), dtype=np.float64)
    h = np.array(x, dtype=np.float64, copy=True)
    for step in range(horizon):
        z = h @ w.T
        _finite_computation(z, "preactivation")
        h = _phi0_value(z)
        poly, _, _ = _interval_data(z, base, c0f, c1f, c2f, c3f, False)
        h = h + poly
        if neuron_ablate is not None:
            h[:, neuron_ablate] = 0.0
        out[:, step] = (h[:, READ[0]] - h[:, READ[1]]) / SQRT2
    return out


def entropy_eff(p):
    nz = p[p > 0]
    if len(nz) == 0:
        return 0.0
    return float(np.exp(-np.sum(nz * np.log(nz))))


def task_profile(x_val, y_val, inv, active, w, c, horizon):
    base_nm = nmse(forward_intervene(x_val, w, c, horizon), y_val, inv, active)
    baseline_mean = float(np.mean(base_nm))
    I = np.empty(len(HIDDEN), dtype=np.float64)
    for j in HIDDEN:
        nm = nmse(forward_intervene(x_val, w, c, horizon, neuron_ablate=j), y_val, inv, active)
        I[j] = float(np.mean(nm)) - baseline_mean
    pos = np.maximum(I, 0.0)
    s = float(pos.sum())
    p = pos / s if s > 0 else np.zeros_like(pos)
    top = sorted(HIDDEN, key=lambda j: (-float(I[j]), j))[:4]
    sig = {j for j in HIDDEN if s > 0 and I[j] > 0 and I[j] >= 0.01 * s}
    return {
        "baseline_mean_nmse": baseline_mean,
        "impact": [float(v) for v in I],
        "positive_profile": [float(v) for v in p],
        "effective_neurons": entropy_eff(p),
        "mean_positive_impact": float(np.sum(pos) / len(HIDDEN)),
        "top4_indices": [int(j) for j in top],
        "significant_indices": sorted(int(j) for j in sig),
    }


def pair_metrics(pa, pb):
    overlap = float(np.sum(np.minimum(np.array(pa["positive_profile"]), np.array(pb["positive_profile"]))))
    top_a, top_b = set(pa["top4_indices"]), set(pb["top4_indices"])
    jacc = len(top_a & top_b) / len(top_a | top_b) if (top_a | top_b) else 0.0
    shared = sorted(set(pa["significant_indices"]) & set(pb["significant_indices"]))
    return {
        "profile_overlap": overlap,
        "top4_jaccard": float(jacc),
        "shared_neurons_count": int(len(shared)),
        "shared_neurons": shared,
    }


def model_arrays(group, d):
    if group == "FULL_SHARED":
        return {"taskA": (d["w0"], d["c"]), "taskB": (d["w0"], d["c"])}
    if group.startswith("PARTIAL_"):
        return {t: (d["w0"] + d[f"U_{t}"] @ d[f"V_{t}"], d["c"]) for t in TASKS}
    return None


def compute_all(cfg):
    data = dict(np.load(SOURCE_ARCHIVE / "data" / "h06ps_dataset.npz", allow_pickle=False))
    raw_val = data["raw_validation"]
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    x_task = {t: embed(raw_val, width, i) for i, t in enumerate(TASKS)}
    inv = {}
    y_val = {}
    for t in TASKS:
        y_tr = data[f"{t}_train"]
        y_val[t] = data[f"{t}_validation"]
        inv[t] = 1.0 / y_tr.var(axis=0, ddof=0)
    recs = {}
    for p in sorted((SOURCE_ARCHIVE / "records").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        recs[(r["group"], int(r["seed"]))] = r
    results = {}
    for seed in cfg["model_seeds"]:
        seed = int(seed)
        seed_res = {}
        # dedicated pair control
        A = recs[("DEDICATED_A", seed)]
        B = recs[("DEDICATED_B", seed)]
        dA = dict(np.load(SOURCE_ARCHIVE / A["checkpoint"], allow_pickle=False))
        dB = dict(np.load(SOURCE_ARCHIVE / B["checkpoint"], allow_pickle=False))
        pA = task_profile(x_task["taskA"], y_val["taskA"], inv["taskA"], active, dA["w"], dA["c"], horizon)
        pB = task_profile(x_task["taskB"], y_val["taskB"], inv["taskB"], active, dB["w"], dB["c"], horizon)
        m = pair_metrics(pA, pB)
        m.update({
            "taskA": pA, "taskB": pB,
            "source_task_pass_count": int(A["final_test_pass"]) + int(B["final_test_pass"]),
        })
        seed_res["DEDICATED_PAIR"] = m
        for group in ("FULL_SHARED", "PARTIAL_R1", "PARTIAL_R2", "PARTIAL_R4"):
            R = recs[(group, seed)]
            d = dict(np.load(SOURCE_ARCHIVE / R["checkpoint"], allow_pickle=False))
            arr = model_arrays(group, d)
            pA = task_profile(x_task["taskA"], y_val["taskA"], inv["taskA"], active, arr["taskA"][0], arr["taskA"][1], horizon)
            pB = task_profile(x_task["taskB"], y_val["taskB"], inv["taskB"], active, arr["taskB"][0], arr["taskB"][1], horizon)
            m = pair_metrics(pA, pB)
            m.update({
                "taskA": pA, "taskB": pB,
                "source_task_pass_count": int(R["final_by_task"]["taskA"]["test_pass"]) + int(R["final_by_task"]["taskB"]["test_pass"]),
            })
            seed_res[group] = m
        results[str(seed)] = seed_res
    return results


def summarize(results, cfg):
    groups = cfg["groups"]
    summary = {}
    for g in groups:
        vals = [results[str(int(s))][g] for s in cfg["model_seeds"]]
        summary[g] = {
            "n": len(vals),
            "median_profile_overlap": float(statistics.median([v["profile_overlap"] for v in vals])),
            "median_top4_jaccard": float(statistics.median([v["top4_jaccard"] for v in vals])),
            "median_shared_neurons_count": float(statistics.median([v["shared_neurons_count"] for v in vals])),
            "median_effective_neurons_A": float(statistics.median([v["taskA"]["effective_neurons"] for v in vals])),
            "median_effective_neurons_B": float(statistics.median([v["taskB"]["effective_neurons"] for v in vals])),
            "median_baseline_mean_nmse_A": float(statistics.median([v["taskA"]["baseline_mean_nmse"] for v in vals])),
            "median_baseline_mean_nmse_B": float(statistics.median([v["taskB"]["baseline_mean_nmse"] for v in vals])),
            "source_task_pass_count": int(sum(v["source_task_pass_count"] for v in vals)),
        }
    ded = summary["DEDICATED_PAIR"]
    r2 = summary["PARTIAL_R2"]
    crit = {
        "overlap_improved": bool(r2["median_profile_overlap"] > ded["median_profile_overlap"]),
        "shared_neurons_not_lower": bool(r2["median_shared_neurons_count"] >= ded["median_shared_neurons_count"]),
        "source_task_quality_preserved": bool(r2["source_task_pass_count"] >= ded["source_task_pass_count"]),
    }
    verdict = "R12_CIRCUIT_REUSE_V2_SUPPORTED" if all(crit.values()) else "R12_CIRCUIT_REUSE_V2_NOT_SUPPORTED"
    return summary, crit, verdict


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for rel, info in man["files"].items():
        if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]:
            raise SystemExit(f"manifest text hash mismatch {rel}")
    if raw_hash(SOURCE_ARCHIVE_MANIFEST) != man["source"]["source_archive_manifest_raw_sha256"]:
        raise SystemExit("source archive manifest hash mismatch")
    for row in list(__import__("csv").DictReader(SOURCE_ARCHIVE_MANIFEST.open(encoding="utf-8", newline=""))):
        p = SOURCE_ARCHIVE / row["relative_path"]
        if not p.is_file() or str(p.stat().st_size) != row["bytes"] or raw_hash(p) != row["sha256"]:
            raise SystemExit(f"source archive entry mismatch {row['relative_path']}")
    results = compute_all(cfg)
    summary, crit, verdict = summarize(results, cfg)
    analysis = {
        "study": "ARC-AOS", "version": "r12_circuit_reuse_v2",
        "kind": "zero_new_learning_circuit_reuse_analysis",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config": cfg,
        "new_learning_attempts": 0, "prior_learning_attempts": 1919,
        "cumulative_learning_attempts": 1919, "global_learning_run_cap": 2000,
        "source_verification": {"archive_manifest_files": 37, "source_dataset_sha256_raw": man["source"]["source_dataset_sha256_raw"]},
        "per_seed": results, "summary": summary,
        "criteria": crit, "verdict": verdict,
        "limits": "Zero new learning; re-analysis of one width14 two-task H06 v2 archive, 3 seeds, neuron-impact ablation proxies on validation512, index-matched dedicated-pair control cannot fully exclude initialization/coordinate-ordering effects; top4 Jaccard/profile overlap are proxies, not circuit equivalence or cumulative capability/cost/biological/broad R12/H08/H09/final-target verification.",
    }
    (EXP_OUT / "result.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "criteria": crit, "verdict": verdict}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
