"""Independent verifier for h15_tuned_transformer_scaling_v2."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys
from pathlib import Path
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import torch  # noqa: E402
torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.h15_tf2_model import Transformer2LBaseline  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward  # noqa: E402
OUT = ROOT / "experiments" / "h15_tuned_transformer_scaling_v2"
CFG = ROOT / "configs" / "h15_tuned_transformer_scaling_v2.json"
MAN = OUT / "h15tfs_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h15_tuned_transformer_scaling_v2"))


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def embed(raw, width):
    x = np.zeros((len(raw), width), dtype=np.float64)
    x[:, 0] = 0.5 * raw[:, 0]
    x[:, 1] = 0.5 * raw[:, 1]
    return x


def nmse(pred, target, inv, active):
    cols = list(range(pred.shape[1])) if pred.shape[1] == len(active) else list(active)
    r = pred[:, cols] - target
    return np.mean(r * r, axis=0) * inv


def main():
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    man = json.loads(MAN.read_text(encoding="utf-8"))
    ana = json.loads((OUT / "analysis.json").read_text(encoding="utf-8"))
    runs = list(csv.DictReader((OUT / "runs.csv").open(encoding="utf-8", newline="")))
    checks = []

    def check(n, ok, d):
        checks.append({"name": n, "pass": bool(ok), "detail": d})

    bad = [r for r, i in man["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    ds = ARCH / man["dataset"]["path"]
    ds_ok = ds.is_file() and raw_hash(ds) == man["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes", len(bad) == 0 and ds_ok, f"text_files={len(man['text_files'])} bad={bad} dataset_ok={ds_ok}")
    arch = list(csv.DictReader((OUT / "archive_manifest.csv").open(encoding="utf-8", newline="")))
    ab = [r["relative_path"] for r in arch if not (ARCH / r["relative_path"]).is_file() or str((ARCH / r["relative_path"]).stat().st_size) != r["bytes"] or raw_hash(ARCH / r["relative_path"]) != r["sha256"]]
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 109, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data = dict(np.load(ds, allow_pickle=False))
    raw = {s: data[f"raw_{s}"] for s in ("train", "validation", "test")}
    specs = {m["name"]: m for m in cfg["models"]}
    horizon = int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    gate = float(cfg["gate"])
    expected = {f"H15TFS_{m['name']}_{f}_s{s}" for m in cfg["models"] for f in cfg["families"] for s in cfg["model_seeds"]}
    seen = {r["run_id"] for r in runs}
    recs = {}
    gb = [] if seen == expected and len(runs) == 54 else [["grid", len(runs)]]
    for row in runs:
        rid = row["run_id"]
        rp = ARCH / "records" / f"{rid}.json"
        if not rp.is_file():
            gb.append([rid, "missing_record"])
            continue
        rec = json.loads(rp.read_text(encoding="utf-8"))
        recs[rid] = rec
        if rec.get("status") != "ok":
            gb.append([rid, "status"])
        if rec.get("checkpoint") != row["checkpoint"] or rec.get("checkpoint_sha256") != row["checkpoint_sha256"]:
            gb.append([rid, "mismatch"])
    check("run_grid_and_records", len(gb) == 0, f"runs={len(runs)} bad={gb[:5]}")
    qb = []
    maxd = 0.0
    for rid, rec in recs.items():
        ck = ARCH / rec["checkpoint"]
        spec = specs[rec["model"]]
        fam = rec["family"]
        y = {s: data[f"{fam}_{s}"] for s in ("train", "validation", "test")}
        inv = 1.0 / y["train"].var(axis=0, ddof=0)
        if not ck.is_file() or raw_hash(ck) != rec["checkpoint_sha256"]:
            qb.append([rid, "hash"])
            continue
        if spec["arch"] == "ARC":
            wdt = int(spec["width"])
            d = np.load(ck, allow_pickle=False)
            w, c = np.asarray(d["w"]), np.asarray(d["c"])
            pv = kernel_forward(embed(raw["validation"], wdt), w, c, horizon, "A2")
            pt = kernel_forward(embed(raw["test"], wdt), w, c, horizon, "A2")
            params = int(w.size + c.size)
            mac = int(horizon * wdt * wdt)
        else:
            dm = int(spec["d_model"])
            nlayers = int(spec["nlayers"])
            ff = int(spec["ff"])
            net = Transformer2LBaseline(dm, int(spec["nhead"]), ff, horizon, nlayers)
            net.load_state_dict(torch.load(ck, map_location="cpu"))
            net.eval()
            with torch.no_grad():
                pv = net(torch.tensor(raw["validation"], dtype=torch.float32)).numpy().astype(np.float64)
                pt = net(torch.tensor(raw["test"], dtype=torch.float32)).numpy().astype(np.float64)
            params = int(sum(p.numel() for p in net.parameters()))
            mac = int(nlayers * horizon * (4 * dm * dm + 2 * dm * ff) + horizon * 2 * dm + 3 * dm)
        vv = nmse(pv, y["validation"], inv, active)
        vt = nmse(pt, y["test"], inv, active)
        diffs = [float(np.max(np.abs(vv - np.array(rec["final_val_nmse"])))), float(np.max(np.abs(vt - np.array(rec["final_test_nmse"]))))]
        maxd = max(maxd, max(diffs))
        if max(diffs) > 1e-6 or bool(np.all(vv <= gate)) != bool(rec["final_val_pass"]) or bool(np.all(vt <= gate)) != bool(rec["final_test_pass"]):
            qb.append([rid, diffs])
        if int(rec["params"]) != params or int(rec["analytic_mac_per_example"]) != mac:
            qb.append([rid, "params_or_mac"])
    check("checkpoint_quality_replay", len(qb) == 0 and maxd <= 1e-6, f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    summary = {}
    for family in cfg["families"]:
        summary[family] = {}
        for spec in cfg["models"]:
            name = spec["name"]
            rs = [recs[r["run_id"]] for r in runs if r["family"] == family and r["model"] == name]
            summary[family][name] = {
                "n": len(rs),
                "final_val_pass_count": int(sum(r["final_val_pass"] for r in rs)),
                "final_test_pass_count": int(sum(r["final_test_pass"] for r in rs)),
                "median_final_test_mean": float(statistics.median([r["final_test_mean"] for r in rs])),
                "median_final_val_mean": float(statistics.median([r["final_val_mean"] for r in rs])),
                "params": int(rs[0]["params"]),
                "analytic_mac_per_example": int(rs[0]["analytic_mac_per_example"]),
                "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
            }
    selected = {}
    criteria = {}
    for family in cfg["families"]:
        selected[family] = {}
        for dm in (8, 16, 24):
            cand = [m["name"] for m in cfg["models"] if m["arch"] == "TF" and int(m["d_model"]) == dm]
            order = {n: i for i, n in enumerate(cand)}
            selected[family][f"D{dm}"] = sorted(cand, key=lambda n: (-summary[family][n]["final_val_pass_count"], summary[family][n]["median_final_val_mean"], order[n]))[0]
        a = summary[family]["ARC_N56"]
        b = summary[family][selected[family]["D24"]]
        q = bool(a["final_test_pass_count"] >= b["final_test_pass_count"] and a["median_final_test_mean"] <= b["median_final_test_mean"])
        pm = bool(q and a["params"] <= b["params"] and a["analytic_mac_per_example"] <= b["analytic_mac_per_example"])
        criteria[family] = {
            "arc_pass_ge_selected": bool(a["final_test_pass_count"] >= b["final_test_pass_count"]),
            "arc_nmse_le_selected": bool(a["median_final_test_mean"] <= b["median_final_test_mean"]),
            "arc_params_le_selected": bool(a["params"] <= b["params"]),
            "arc_mac_le_selected": bool(a["analytic_mac_per_example"] <= b["analytic_mac_per_example"]),
            "quality": q, "param_mac_efficiency": pm,
        }
    scaling = {}
    for family in cfg["families"]:
        scaling[family] = {}
        for arch_name, names in [("ARC", ["ARC_N14", "ARC_N28", "ARC_N56"]), ("TF", [selected[family]["D8"], selected[family]["D16"], selected[family]["D24"]])]:
            pts = [summary[family][n] for n in names]
            ps = [p["params"] for p in pts]
            macs = [p["analytic_mac_per_example"] for p in pts]
            nmses = [p["median_final_test_mean"] for p in pts]
            cpus = [p["median_cpu_seconds"] for p in pts]
            slope_p = float(np.polyfit(np.log(ps), np.log(nmses), 1)[0]) if all(x > 0 for x in nmses) else None
            slope_m = float(np.polyfit(np.log(macs), np.log(nmses), 1)[0]) if all(x > 0 for x in nmses) else None
            scaling[family][arch_name] = {
                "models": names, "param_range": [min(ps), max(ps)], "mac_range": [min(macs), max(macs)],
                "nmse_range": [min(nmses), max(nmses)], "params_max_over_min": max(ps) / min(ps),
                "mac_max_over_min": max(macs) / min(macs), "nmse_max_over_min": max(nmses) / min(nmses),
                "cpu_max_over_min": max(cpus) / min(cpus),
                "slope_log_nmse_vs_log_params": slope_p, "slope_log_nmse_vs_log_mac": slope_m,
            }
    oq = all(criteria[f]["quality"] for f in cfg["families"])
    opm = all(criteria[f]["param_mac_efficiency"] for f in cfg["families"])
    verdicts = {
        "quality": "H15_TUNED_TFSCALE_ARC_QUALITY_SUPPORTED" if oq else "H15_TUNED_TFSCALE_ARC_QUALITY_NOT_SUPPORTED",
        "param_mac_efficiency": "H15_TUNED_TFSCALE_ARC_PARAM_MAC_EFFICIENCY_SUPPORTED" if opm else "H15_TUNED_TFSCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED",
    }
    vb = []
    if ana["summary"] != summary or ana["selected_by_validation"] != selected or ana["criteria"] != criteria or ana["scaling_descriptive"] != scaling or ana["verdicts"] != verdicts:
        vb.append("analysis")
    if ana["new_learning_attempts"] != 54 or ana["prior_learning_attempts"] != 1919 or ana["cumulative_learning_attempts"] != 1973 or ana["global_learning_run_cap"] != 2000:
        vb.append("ledger")
    check("analysis_selection_scaling_verdicts_and_ledger_recomputed", len(vb) == 0, f"verdicts={verdicts} selected={selected} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h15_tuned_transformer_scaling_v2", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": verdicts, "new_learning_attempts": 54,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
