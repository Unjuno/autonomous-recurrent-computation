"""H15/R16/R17 tuned Transformer width-scaling multi-task runner v2 (54 fresh runs)."""
from __future__ import annotations
import csv, hashlib, json, math, os, statistics, sys, time
from datetime import datetime, timezone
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
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402
EXP_OUT = ROOT / "experiments" / "h15_tuned_transformer_scaling_v2"
CONFIG_PATH = ROOT / "configs" / "h15_tuned_transformer_scaling_v2.json"
MANIFEST_PATH = EXP_OUT / "h15tfs_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h15_tuned_transformer_scaling_v2"))
VERSION = "h15_tuned_transformer_scaling_v2"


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


def adaptive_adam(w, c, opt, gw, gc, lr):
    norm = math.sqrt(float(np.dot(gw.ravel(), gw.ravel())) + float(np.dot(gc.ravel(), gc.ravel())))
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


def main():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel, info in man["text_files"].items():
        if text_hash(REPO / rel) != info["sha256"]:
            raise SystemExit(f"text hash mismatch {rel}")
    ds = ARCHIVE / man["dataset"]["path"]
    if raw_hash(ds) != man["dataset"]["sha256_raw"]:
        raise SystemExit("dataset hash mismatch")
    data = dict(np.load(ds, allow_pickle=False))
    raw = {s: data[f"raw_{s}"] for s in ("train", "validation", "test")}
    horizon = int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    upd, batch, lr0, gate, ev = int(cfg["updates"]), int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["gate"]), int(cfg["eval_interval"])
    clip = float(cfg["clip"])
    (ARCHIVE / "checkpoints").mkdir(parents=True, exist_ok=True)
    (ARCHIVE / "records").mkdir(parents=True, exist_ok=True)
    records = []
    total = len(cfg["models"]) * len(cfg["families"]) * len(cfg["model_seeds"])
    for spec in cfg["models"]:
        for family in cfg["families"]:
            y = {s: data[f"{family}_{s}"] for s in ("train", "validation", "test")}
            inv = 1.0 / y["train"].var(axis=0, ddof=0)
            for seed in cfg["model_seeds"]:
                seed = int(seed)
                name = spec["name"]
                rid = f"H15TFS_{name}_{family}_s{seed}"
                wall0, cpu0 = time.perf_counter(), time.process_time()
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
                        if not math.isfinite(float(loss)):
                            raise FloatingPointError("non-finite ARC loss")
                        w, c = adaptive_adam(w, c, opt, gw, gc, lr0)
                        if step % ev == 0:
                            vm = evs("validation")
                            hist.append({"update": step, "val_nmse": vm, "val_pass": bool(np.all(np.array(vm) <= gate))})
                    fv = evs("validation")
                    ft = evs("test")
                    ck = ARCHIVE / "checkpoints" / f"{rid}.npz"
                    np.savez_compressed(ck, w=w, c=c, update=np.array(upd, dtype=np.int64))
                    params = int(w.size + c.size)
                    mac = int(horizon * width * width)
                else:
                    d = int(spec["d_model"])
                    nlayers = int(spec["nlayers"])
                    ff = int(spec["ff"])
                    lr = float(spec["lr"])
                    torch.manual_seed(seed)
                    net = Transformer2LBaseline(d, int(spec["nhead"]), ff, horizon, nlayers)
                    params = int(sum(p.numel() for p in net.parameters()))
                    mac = int(nlayers * horizon * (4 * d * d + 2 * d * ff) + horizon * 2 * d + 3 * d)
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
                        if not torch.isfinite(loss):
                            raise FloatingPointError("non-finite Transformer loss")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
                        opt.step()
                        if step % ev == 0:
                            vm = [float(v) for v in nmse(pred(raw["validation"]), y["validation"], inv, active)]
                            hist.append({"update": step, "val_nmse": vm, "val_pass": bool(np.all(np.array(vm) <= gate))})
                    fv = [float(v) for v in nmse(pred(raw["validation"]), y["validation"], inv, active)]
                    ft = [float(v) for v in nmse(pred(raw["test"]), y["test"], inv, active)]
                    ck = ARCHIVE / "checkpoints" / f"{rid}.pt"
                    torch.save(net.state_dict(), ck)
                cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
                rec = {
                    "run_id": rid, "version": VERSION, "model": name, "arch": spec["arch"], "family": family,
                    "spec": spec, "seed": seed, "status": "ok", "updates": upd, "width": spec.get("width", 2),
                    "horizon": horizon, "gate": gate, "final_val_nmse": fv, "final_test_nmse": ft,
                    "final_val_pass": bool(np.all(np.array(fv) <= gate)), "final_test_pass": bool(np.all(np.array(ft) <= gate)),
                    "final_val_mean": float(np.mean(fv)), "final_test_mean": float(np.mean(ft)), "history": hist,
                    "params": params, "analytic_mac_per_example": mac, "cpu_seconds": cpu, "wall_seconds": wall,
                    "checkpoint": f"checkpoints/{ck.name}", "checkpoint_sha256": raw_hash(ck),
                    "generated_utc": datetime.now(timezone.utc).isoformat(),
                }
                (ARCHIVE / "records" / f"{rid}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
                records.append(rec)
                print(f"[{len(records)}/{total}] {rid} pass={rec['final_test_pass']} mean={rec['final_test_mean']:.3e} params={params} cpu={cpu:.2f}s", flush=True)
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["run_id", "model", "arch", "family", "seed", "final_val_pass", "final_test_pass", "final_val_mean", "final_test_mean", "params", "analytic_mac_per_example", "cpu_seconds", "wall_seconds", "checkpoint", "checkpoint_sha256"]
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            wr.writerow({k: (f"{r[k]:.17g}" if isinstance(r[k], float) else r[k]) for k in fields})
    summary = {}
    for family in cfg["families"]:
        summary[family] = {}
        for spec in cfg["models"]:
            name = spec["name"]
            rs = [r for r in records if r["family"] == family and r["model"] == name]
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
        for d in (8, 16, 24):
            cand = [m["name"] for m in cfg["models"] if m["arch"] == "TF" and int(m["d_model"]) == d]
            order = {n: i for i, n in enumerate(cand)}
            sel = sorted(cand, key=lambda n: (-summary[family][n]["final_val_pass_count"], summary[family][n]["median_final_val_mean"], order[n]))[0]
            selected[family][f"D{d}"] = sel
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
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_tuned_transformer_scaling_pilot_v2",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "new_learning_attempts": 54, "prior_learning_attempts": 1919,
        "cumulative_learning_attempts": 1973, "global_learning_run_cap": 2000,
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "summary": summary, "selected_by_validation": selected, "criteria": criteria,
        "scaling_descriptive": scaling, "verdicts": verdicts,
        "limits": "Two synthetic tasks, 3 fresh seeds, 6000 updates, Transformer widths8/16/24 with2-point validation LR grid, ARC widths14/28/56 fixed lr, CPU/PyTorch-vs-NumPy timing confounded; no d32+/Mamba/RWKV/modern LLM/language/KV-cache/GPU/FLOP-matched/theorem or broad H15/R16/R17/final-target claim.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verdicts": verdicts, "selected_by_validation": selected, "criteria": criteria, "scaling_descriptive": scaling}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
