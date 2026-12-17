"""Independent verifier for r17_multiarch_function_scaling_v1."""
from __future__ import annotations
import csv, hashlib, json, math, os, statistics, sys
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
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402
from src.h15_gru_model import GRUBaseline  # noqa: E402
from src.h15_tf2_model import Transformer2LBaseline  # noqa: E402
OUT = ROOT / "experiments" / "r17_multiarch_function_scaling_v1"
CFG = ROOT / "configs" / "r17_multiarch_function_scaling_v1.json"
MAN = OUT / "h17m_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_r17_multiarch_function_scaling_v1"))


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
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(width, width)))
    return q * np.where(np.diag(r) >= 0, 1.0, -1.0)


def adam_step(w, c, opt, gw, gc, lr, clip=1.0):
    norm = math.sqrt(float(np.dot(gw.ravel(), gw.ravel())) + float(np.dot(gc.ravel(), gc.ravel())))
    sc = min(1.0, clip / max(norm, 1e-12))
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
    r = pred[:, list(active)] - target
    return np.mean(r * r, axis=0) * inv


def nmse_cols(pred, target, inv):
    r = pred - target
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
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 55, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data = dict(np.load(ds, allow_pickle=False))
    raw = {s: data[f"raw_{s}"] for s in ("train", "validation", "test")}
    targets = {s: data[f"targets_{s}"] for s in ("train", "validation", "test")}
    active_map = {int(k): tuple(int(t) for t in v) for k, v in cfg["active_times_map"].items()}
    expected = {f"R17M_{a}_K{k}_s{s}" for a in cfg["architectures"] for k in cfg["function_counts"] for s in cfg["model_seeds"]}
    seen = {r["run_id"] for r in runs}
    recs = {}
    gb = [] if seen == expected and len(runs) == 27 else [["grid", len(runs)]]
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
    horizon = int(cfg["horizon"])
    upd, batch, gate, ev, clip = int(cfg["updates"]), int(cfg["batch"]), float(cfg["gate"]), int(cfg["eval_interval"]), float(cfg["clip"])
    lr_arc, lr_torch = float(cfg["learning_rate_arc"]), float(cfg["learning_rate_torch"])
    for rid, rec in recs.items():
        ck = ARCH / rec["checkpoint"]
        if not ck.is_file() or raw_hash(ck) != rec["checkpoint_sha256"]:
            qb.append([rid, "hash"])
            continue
        arch_name, K, seed = rec["architecture"], int(rec["function_count"]), int(rec["seed"])
        active = active_map[K]
        y = {s: targets[s][:, :K] for s in ("train", "validation", "test")}
        inv = 1.0 / y["train"].var(axis=0, ddof=0)
        history = []
        first_gate = None
        if arch_name == "ARC_N28":
            width = int(cfg["width_arc"])
            x = {s: embed(raw[s], width) for s in ("train", "validation", "test")}
            rng = np.random.default_rng(seed + 900000)
            w = initial_w(width, seed)
            c = np.zeros((width, 8), dtype=np.float64)
            opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w), "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}

            def eval_split(split):
                return [float(v) for v in nmse(kernel_forward(x[split], w, c, horizon, "A2"), y[split], inv, active)]

            v0 = eval_split("validation")
            if np.all(np.array(v0) <= gate):
                first_gate = 0
            history.append({"update": 0, "val_nmse": v0, "val_pass": bool(np.all(np.array(v0) <= gate))})
            for step in range(1, upd + 1):
                idx = rng.integers(0, len(x["train"]), batch)
                loss, gw, gc = kernel_loss_grad(x["train"][idx], y["train"][idx], w, c, horizon, active, inv, "A2", compute_grad_c=True)
                w, c = adam_step(w, c, opt, gw, gc, lr_arc, clip)
                if step % ev == 0:
                    vv = eval_split("validation")
                    vp = bool(np.all(np.array(vv) <= gate))
                    history.append({"update": step, "val_nmse": vv, "val_pass": vp})
                    if vp and first_gate is None:
                        first_gate = step
            fv = eval_split("validation")
            ft = eval_split("test")
            d = np.load(ck, allow_pickle=False)
            dw = float(np.max(np.abs(np.asarray(d["w"]) - w)))
            dc = float(np.max(np.abs(np.asarray(d["c"]) - c)))
            maxd = max(maxd, dw, dc)
            if max(dw, dc) > 1e-10:
                qb.append([rid, "checkpoint_replay", dw, dc])
            params = int(w.size + c.size)
            mac = int(horizon * width * width)
        else:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed + 900000)
            if arch_name == "GRU_H16":
                hidden = int(cfg["gru_hidden"])
                model = GRUBaseline(hidden, horizon)
                params = int(sum(p.numel() for p in model.parameters()))
                mac = int(horizon * (3 * (2 * hidden + hidden * hidden)) + 3 * hidden + 3)
            else:
                dm, ff, nl = int(cfg["tf_d_model"]), int(cfg["tf_ff"]), int(cfg["tf_nlayers"])
                model = Transformer2LBaseline(dm, int(cfg["tf_nhead"]), ff, horizon, nl)
                params = int(sum(p.numel() for p in model.parameters()))
                mac = int(nl * horizon * (4 * dm * dm + 2 * dm * ff) + horizon * 2 * dm + 3 * dm)
            opt = torch.optim.Adam(model.parameters(), lr=lr_torch)
            xtr = torch.tensor(raw["train"], dtype=torch.float32)
            ytr = torch.tensor(y["train"], dtype=torch.float32)
            inv_t = torch.tensor(inv, dtype=torch.float32)

            def pred_arr(arr):
                model.eval()
                with torch.no_grad():
                    p = model(torch.tensor(arr, dtype=torch.float32))[:, :K].numpy().astype(np.float64)
                model.train()
                return p

            v0 = nmse_cols(pred_arr(raw["validation"]), y["validation"], inv)
            if np.all(v0 <= gate):
                first_gate = 0
            history.append({"update": 0, "val_nmse": [float(v) for v in v0], "val_pass": bool(np.all(v0 <= gate))})
            for step in range(1, upd + 1):
                idx = rng.integers(0, len(xtr), batch)
                xb = xtr[torch.from_numpy(idx)]
                yb = ytr[torch.from_numpy(idx)]
                opt.zero_grad()
                pred = model(xb)[:, :K]
                loss = (((pred - yb) ** 2) * inv_t).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step()
                if step % ev == 0:
                    vv = nmse_cols(pred_arr(raw["validation"]), y["validation"], inv)
                    vp = bool(np.all(vv <= gate))
                    history.append({"update": step, "val_nmse": [float(v) for v in vv], "val_pass": vp})
                    if vp and first_gate is None:
                        first_gate = step
            fv = nmse_cols(pred_arr(raw["validation"]), y["validation"], inv)
            ft = nmse_cols(pred_arr(raw["test"]), y["test"], inv)
            saved = torch.load(ck, map_location="cpu")
            wd = max(float(torch.max(torch.abs(saved[k] - model.state_dict()[k])).item()) for k in saved)
            maxd = max(maxd, wd)
            if wd > 1e-5:
                qb.append([rid, "checkpoint_replay", wd])
        md = max(float(np.max(np.abs(fv - np.array(rec["final_val_nmse"])))), float(np.max(np.abs(ft - np.array(rec["final_test_nmse"])))))
        maxd = max(maxd, md)
        if md > 1e-5 or bool(np.all(np.asarray(fv) <= gate)) != rec["final_val_pass"] or bool(np.all(np.asarray(ft) <= gate)) != rec["final_test_pass"] or first_gate != rec["first_gate_update"]:
            qb.append([rid, "metrics_or_gate", md])
        if len(history) != len(rec["history"]):
            qb.append([rid, "history_len"])
        else:
            for h1, h2 in zip(history, rec["history"]):
                if h1["update"] != h2["update"] or h1["val_pass"] != h2["val_pass"] or float(np.max(np.abs(np.array(h1["val_nmse"]) - np.array(h2["val_nmse"])))) > 1e-5:
                    qb.append([rid, "history_mismatch", h1["update"]])
                    break
        if int(rec["params"]) != params or int(rec["analytic_mac_per_example"]) != mac:
            qb.append([rid, "params_mac"])
    check("full_training_replay_quality_gate_and_metrics", len(qb) == 0 and maxd <= 1e-5, f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    summary = {}
    for arch_name in cfg["architectures"]:
        summary[arch_name] = {}
        for k0 in cfg["function_counts"]:
            K = int(k0)
            rs = [recs[r["run_id"]] for r in runs if r["architecture"] == arch_name and int(r["function_count"]) == K]
            summary[arch_name][str(K)] = {
                "n": len(rs), "final_val_pass_count": int(sum(r["final_val_pass"] for r in rs)),
                "final_test_pass_count": int(sum(r["final_test_pass"] for r in rs)),
                "median_final_test_mean": float(statistics.median([r["final_test_mean"] for r in rs])),
                "median_final_val_mean": float(statistics.median([r["final_val_mean"] for r in rs])),
                "median_first_gate_value": float(statistics.median([r["first_gate_value"] for r in rs])),
                "gated_count": int(sum(r["first_gate_update"] is not None for r in rs)),
                "censored_count": int(sum(r["first_gate_update"] is None for r in rs)),
                "params": int(rs[0]["params"]), "analytic_mac_per_example": int(rs[0]["analytic_mac_per_example"]),
                "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
            }
    quality_all = all(summary[a][str(k)]["final_test_pass_count"] == 3 for a in cfg["architectures"] for k in cfg["function_counts"])
    monotone = all(summary[a]["1"]["median_first_gate_value"] <= summary[a]["2"]["median_first_gate_value"] <= summary[a]["3"]["median_first_gate_value"] for a in cfg["architectures"])
    verdict = "R17_ARCH_FUNCTION_COUNT_ACQUISITION_SUPPORTED" if (quality_all and monotone) else "R17_ARCH_FUNCTION_COUNT_ACQUISITION_NOT_SUPPORTED"
    slopes = {}
    for arch_name in cfg["architectures"]:
        ks = [int(k) for k in cfg["function_counts"]]
        ts = [summary[arch_name][str(k)]["median_first_gate_value"] for k in ks]
        slopes[arch_name] = float(np.polyfit(np.log(ks), np.log(ts), 1)[0]) if all(t > 0 for t in ts) else None
    cross_k3 = {a: {k: summary[a]["3"][k] for k in ("median_first_gate_value", "median_final_test_mean", "params", "analytic_mac_per_example", "median_cpu_seconds")} for a in cfg["architectures"]}
    vb = []
    if ana["summary"] != summary or ana["criteria"] != {"quality_all_configs": bool(quality_all), "function_count_monotone": bool(monotone)} or ana["verdict"] != verdict or ana["slopes_log_time_vs_log_K"] != slopes or ana["cross_architecture_K3"] != cross_k3:
        vb.append("analysis")
    if ana["new_learning_attempts"] != 27 or ana["prior_learning_attempts"] != 2189 or ana["cumulative_learning_attempts"] != 2216:
        vb.append("ledger")
    check("analysis_summary_slopes_verdict_and_ledger_recomputed", len(vb) == 0, f"verdict={verdict} criteria={ana['criteria']} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "r17_multiarch_function_scaling_v1", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdict": verdict, "new_learning_attempts": 27,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
