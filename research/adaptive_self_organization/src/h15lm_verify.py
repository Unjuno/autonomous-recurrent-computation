"""Independent verifier for h15_large_multiarch_scaling_v1 (full training replay, parallel)."""
from __future__ import annotations
import csv, hashlib, json, math, os, statistics, sys
from concurrent.futures import ProcessPoolExecutor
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
from src.h15_gru_model import GRUBaseline  # noqa: E402
from src.h15_tf2_model import Transformer2LBaseline  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402
OUT = ROOT / "experiments" / "h15_large_multiarch_scaling_v1"
CFG = ROOT / "configs" / "h15_large_multiarch_scaling_v1.json"
MAN = OUT / "h15lm_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h15_large_multiarch_scaling_v1"))
DATASET_PATH = ARCH / "data" / "h15lm_dataset.npz"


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


def initial_w(width, seed):
    rng = np.random.default_rng(int(seed))
    q, r = np.linalg.qr(rng.normal(size=(width, width)))
    return q * np.where(np.diag(r) >= 0, 1.0, -1.0)


def adaptive_adam(w, c, opt, gw, gc, lr):
    norm = math.sqrt(float(np.dot(gw.ravel(), gw.ravel())) + float(np.dot(gc.ravel(), gc.ravel())))
    if not math.isfinite(norm):
        raise FloatingPointError("non-finite grad norm")
    sc = min(1.0, 1.0 / max(norm, 1e-12))
    t = opt["step"] + 1
    g_w, g_c = gw * sc, gc * sc
    m_w = 0.9 * opt["m_w"] + 0.1 * g_w
    v_w = 0.999 * opt["v_w"] + 0.001 * g_w * g_w
    nw = w - lr * (m_w / (1.0 - 0.9 ** t)) / (np.sqrt(v_w / (1.0 - 0.999 ** t)) + 1e-8)
    m_c = 0.9 * opt["m_c"] + 0.1 * g_c
    v_c = 0.999 * opt["v_c"] + 0.001 * g_c * g_c
    nc = c - lr * (m_c / (1.0 - 0.9 ** t)) / (np.sqrt(v_c / (1.0 - 0.999 ** t)) + 1e-8)
    opt.update(m_w=m_w, v_w=v_w, m_c=m_c, v_c=v_c, step=t)
    return nw, nc


def nmse(pred, target, inv, active):
    cols = list(range(pred.shape[1])) if pred.shape[1] == len(active) else list(active)
    r = pred[:, cols] - target
    return np.mean(r * r, axis=0) * inv


def hist_compare(h1, h2):
    diffs = []
    if len(h1) != len(h2):
        return [1e9]
    maxd = 0.0
    for a, b in zip(h1, h2):
        if int(a["update"]) != int(b["update"]):
            return [1e9]
        if bool(a.get("val_pass", False)) != bool(b.get("val_pass", False)):
            diffs.append(1.0)
        va = np.array(a["val_nmse"], dtype=float)
        vb = np.array(b["val_nmse"], dtype=float)
        maxd = max(maxd, float(np.max(np.abs(va - vb))))
    return diffs + ([maxd] if maxd > 1e-5 else [])


def verify_one(rec):
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
    raw = {s: data[f"raw_{s}"] for s in ("train", "validation", "test")}
    family = rec["family"]
    y = {s: data[f"{family}_{s}"] for s in ("train", "validation", "test")}
    inv = 1.0 / y["train"].var(axis=0, ddof=0)
    horizon = int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    upd, batch, lr0, gate, ev, clip = int(cfg["updates"]), int(cfg["batch"]), float(cfg["learning_rate_arc"]), float(cfg["gate"]), int(cfg["eval_interval"]), float(cfg["clip"])
    spec = rec["spec"]
    seed = int(rec["seed"])
    bad = []
    maxd = 0.0
    ck = ARCH / rec["checkpoint"]
    if not ck.is_file() or raw_hash(ck) != rec["checkpoint_sha256"]:
        return {"rid": rec["run_id"], "bad": [["checkpoint_hash"]], "maxd": maxd}
    rng = np.random.default_rng(seed + 900000)
    hist = []
    if spec["arch"] == "ARC":
        width = int(spec["width"])
        x = {s: embed(raw[s], width) for s in ("train", "validation", "test")}
        w = initial_w(width, seed)
        c = np.zeros((width, 8), dtype=np.float64)
        opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w), "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}

        def evs(s):
            return [float(v) for v in nmse(kernel_forward(x[s], w, c, horizon, "A2"), y[s], inv, active)]

        hist.append({"update": 0, "val_nmse": evs("validation")})
        for step in range(1, upd + 1):
            idx = rng.integers(0, len(x["train"]), batch)
            loss, gw, gc = kernel_loss_grad(x["train"][idx], y["train"][idx], w, c, horizon, active, inv, "A2")
            w, c = adaptive_adam(w, c, opt, gw, gc, lr0)
            if step % ev == 0:
                vm = evs("validation")
                hist.append({"update": step, "val_nmse": vm, "val_pass": bool(np.all(np.array(vm) <= gate))})
        fv, ft = evs("validation"), evs("test")
        d = np.load(ck, allow_pickle=False)
        ck_diff = max(float(np.max(np.abs(np.asarray(d["w"]) - w))), float(np.max(np.abs(np.asarray(d["c"]) - c))))
        params = int(w.size + c.size)
        mac = int(horizon * width * width)
    else:
        torch.manual_seed(seed)
        if spec["arch"] == "GRU":
            hidden, lr = int(spec["hidden"]), float(spec["lr"])
            net = GRUBaseline(hidden, horizon)
            params = int(sum(p.numel() for p in net.parameters()))
            mac = int(horizon * (3 * (2 * hidden + hidden * hidden)) + 3 * hidden + 3)
        else:
            dm, nh, ff, nl, lr = int(spec["d_model"]), int(spec["nhead"]), int(spec["ff"]), int(spec["nlayers"]), float(spec["lr"])
            net = Transformer2LBaseline(dm, nh, ff, horizon, nl)
            params = int(sum(p.numel() for p in net.parameters()))
            mac = int(nl * horizon * (4 * dm * dm + 2 * dm * ff) + horizon * 2 * dm + 3 * dm)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        xtr = torch.tensor(raw["train"], dtype=torch.float32)
        ytr = torch.tensor(y["train"], dtype=torch.float32)
        inv_t = torch.tensor(inv, dtype=torch.float32)

        def pred(arr):
            with torch.no_grad():
                return net(torch.tensor(arr, dtype=torch.float32)).numpy().astype(np.float64)

        hist.append({"update": 0, "val_nmse": [float(v) for v in nmse(pred(raw["validation"]), y["validation"], inv, active)]})
        for step in range(1, upd + 1):
            idx = rng.integers(0, len(xtr), batch)
            xb = xtr[torch.from_numpy(idx)]
            yb = ytr[torch.from_numpy(idx)]
            opt.zero_grad()
            loss = (((net(xb) - yb) ** 2) * inv_t).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
            opt.step()
            if step % ev == 0:
                vm = [float(v) for v in nmse(pred(raw["validation"]), y["validation"], inv, active)]
                hist.append({"update": step, "val_nmse": vm, "val_pass": bool(np.all(np.array(vm) <= gate))})
        fv = [float(v) for v in nmse(pred(raw["validation"]), y["validation"], inv, active)]
        ft = [float(v) for v in nmse(pred(raw["test"]), y["test"], inv, active)]
        saved = torch.load(ck, map_location="cpu")
        sd = net.state_dict()
        ck_diff = max(float(torch.max(torch.abs(saved[k] - sd[k])).item()) for k in saved)
    maxd = max(maxd, ck_diff)
    if ck_diff > 1e-5:
        bad.append(["checkpoint_state", ck_diff])
    md = max(
        float(np.max(np.abs(np.array(fv) - np.array(rec["final_val_nmse"])))),
        float(np.max(np.abs(np.array(ft) - np.array(rec["final_test_nmse"])))),
        abs(float(np.mean(fv)) - rec["final_val_mean"]),
        abs(float(np.mean(ft)) - rec["final_test_mean"]),
    )
    maxd = max(maxd, md)
    if md > 1e-5:
        bad.append(["metrics", md])
    if bool(np.all(np.array(fv) <= gate)) != rec["final_val_pass"] or bool(np.all(np.array(ft) <= gate)) != rec["final_test_pass"]:
        bad.append(["pass_flags"])
    hb = hist_compare(hist, rec["history"])
    if hb:
        bad.append(["history", hb[:2]])
        maxd = max(maxd, max([x for x in hb if isinstance(x, (int, float))], default=0.0))
    if params != int(rec["params"]) or mac != int(rec["analytic_mac_per_example"]):
        bad.append(["params_mac", params, mac])
    return {"rid": rec["run_id"], "bad": bad, "maxd": maxd}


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
    ab = [
        r["relative_path"] for r in arch
        if not (ARCH / r["relative_path"]).is_file()
        or str((ARCH / r["relative_path"]).stat().st_size) != r["bytes"]
        or raw_hash(ARCH / r["relative_path"]) != r["sha256"]
    ]
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 157, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    expected = {f"H15LM_{sp['name']}_{f}_s{int(s)}" for sp in cfg["models"] for f in cfg["families"] for s in cfg["model_seeds"]}
    seen = {r["run_id"] for r in runs}
    recs = {}
    gb = [] if seen == expected and len(runs) == 78 else [["grid", len(runs)]]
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
            gb.append([rid, "checkpoint_mismatch"])
    check("run_grid_and_records", len(gb) == 0, f"runs={len(runs)} bad={gb[:5]}")
    tasks = [recs[rid] for rid in sorted(recs)]
    maxd = 0.0
    qb = []
    if tasks:
        with ProcessPoolExecutor(max_workers=int(cfg["workers"])) as ex:
            for res in ex.map(verify_one, tasks):
                maxd = max(maxd, res["maxd"])
                if res["bad"]:
                    qb.extend([res["rid"], res["bad"][:4]])
    check("full_training_history_checkpoint_and_metrics_replay", len(qb) == 0 and maxd <= 1e-5, f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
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
    criteria_gru, criteria_tf = {}, {}
    for family in cfg["families"]:
        selected[family] = {}
        for arch_key, hidden_or_d, key_fn in [
            ("GRU", 16, lambda s: int(s["hidden"]) == 16), ("GRU", 32, lambda s: int(s["hidden"]) == 32),
            ("GRU", 64, lambda s: int(s["hidden"]) == 64), ("TF", 16, lambda s: int(s["d_model"]) == 16),
            ("TF", 32, lambda s: int(s["d_model"]) == 32),
        ]:
            cand = [m["name"] for m in cfg["models"] if m["arch"] == arch_key and key_fn(m)]
            order = {n: i for i, n in enumerate(cand)}
            sel = sorted(cand, key=lambda n: (-summary[family][n]["final_val_pass_count"], summary[family][n]["median_final_val_mean"], order[n]))[0]
            label = f"GRU_H{hidden_or_d}" if arch_key == "GRU" else f"TF_D{hidden_or_d}"
            selected[family][label] = sel
        a = summary[family]["ARC_N112"]
        for sel_label, out_dict in [("GRU_H64", criteria_gru), ("TF_D32", criteria_tf)]:
            b = summary[family][selected[family][sel_label]]
            q = bool(a["final_test_pass_count"] >= b["final_test_pass_count"] and a["median_final_test_mean"] <= b["median_final_test_mean"])
            out_dict[family] = {
                "baseline_selected": selected[family][sel_label],
                "arc_pass_ge_selected": bool(a["final_test_pass_count"] >= b["final_test_pass_count"]),
                "arc_nmse_le_selected": bool(a["median_final_test_mean"] <= b["median_final_test_mean"]),
                "arc_params_le_selected": bool(a["params"] <= b["params"]),
                "arc_mac_le_selected": bool(a["analytic_mac_per_example"] <= b["analytic_mac_per_example"]),
                "quality": q,
                "param_mac_efficiency": bool(q and a["params"] <= b["params"] and a["analytic_mac_per_example"] <= b["analytic_mac_per_example"]),
            }
    scaling = {}
    for family in cfg["families"]:
        scaling[family] = {}
        arch_names = [
            ("ARC", ["ARC_N28", "ARC_N56", "ARC_N112"]),
            ("GRU", [selected[family]["GRU_H16"], selected[family]["GRU_H32"], selected[family]["GRU_H64"]]),
            ("TF", [selected[family]["TF_D16"], selected[family]["TF_D32"]]),
        ]
        for arch_key, names in arch_names:
            pts = [summary[family][n] for n in names]
            ps = [p["params"] for p in pts]
            macs = [p["analytic_mac_per_example"] for p in pts]
            nmses = [p["median_final_test_mean"] for p in pts]
            cpus = [p["median_cpu_seconds"] for p in pts]
            slope_p = float(np.polyfit(np.log(ps), np.log(nmses), 1)[0]) if len(ps) >= 3 and all(x > 0 for x in nmses) else None
            slope_m = float(np.polyfit(np.log(macs), np.log(nmses), 1)[0]) if len(macs) >= 3 and all(x > 0 for x in nmses) else None
            scaling[family][arch_key] = {
                "models": names, "param_range": [min(ps), max(ps)], "mac_range": [min(macs), max(macs)],
                "nmse_range": [min(nmses), max(nmses)], "params_max_over_min": max(ps) / min(ps),
                "mac_max_over_min": max(macs) / min(macs), "nmse_max_over_min": max(nmses) / min(nmses),
                "cpu_max_over_min": max(cpus) / min(cpus), "slope_log_nmse_vs_log_params": slope_p,
                "slope_log_nmse_vs_log_mac": slope_m,
            }
    qg = all(criteria_gru[f]["quality"] for f in cfg["families"])
    pg = all(criteria_gru[f]["param_mac_efficiency"] for f in cfg["families"])
    qt = all(criteria_tf[f]["quality"] for f in cfg["families"])
    pt = all(criteria_tf[f]["param_mac_efficiency"] for f in cfg["families"])
    verdicts = {
        "vs_gru_quality": "H15_LARGE_ARC_VS_GRU_QUALITY_SUPPORTED" if qg else "H15_LARGE_ARC_VS_GRU_QUALITY_NOT_SUPPORTED",
        "vs_gru_param_mac": "H15_LARGE_ARC_VS_GRU_PARAM_MAC_EFFICIENCY_SUPPORTED" if pg else "H15_LARGE_ARC_VS_GRU_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED",
        "vs_tf_quality": "H15_LARGE_ARC_VS_TF_QUALITY_SUPPORTED" if qt else "H15_LARGE_ARC_VS_TF_QUALITY_NOT_SUPPORTED",
        "vs_tf_param_mac": "H15_LARGE_ARC_VS_TF_PARAM_MAC_EFFICIENCY_SUPPORTED" if pt else "H15_LARGE_ARC_VS_TF_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED",
        "overall_quality": "H15_LARGE_MULTIARCH_ARC_QUALITY_SUPPORTED" if (qg and qt) else "H15_LARGE_MULTIARCH_ARC_QUALITY_NOT_SUPPORTED",
        "overall_param_mac_efficiency": "H15_LARGE_MULTIARCH_ARC_PARAM_MAC_EFFICIENCY_SUPPORTED" if (pg and pt) else "H15_LARGE_MULTIARCH_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED",
    }
    vb = []
    if ana["summary"] != summary or ana["selected_by_validation"] != selected or ana["criteria"] != {"vs_gru": criteria_gru, "vs_tf": criteria_tf} or ana["scaling_descriptive"] != scaling or ana["verdicts"] != verdicts:
        vb.append("analysis")
    if ana["new_learning_attempts"] != 78 or ana["prior_learning_attempts"] != 2336 or ana["cumulative_learning_attempts"] != 2414:
        vb.append("ledger")
    check("analysis_summary_selection_scaling_verdicts_and_ledger_recomputed", len(vb) == 0, f"verdicts={verdicts} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h15_large_multiarch_scaling_v1", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": verdicts,
        "selected_by_validation": selected, "new_learning_attempts": 78,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
