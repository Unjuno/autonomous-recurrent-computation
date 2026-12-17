"""R17/H15 multi-architecture function-count acquisition-scaling runner v1 (27 fresh runs)."""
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
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402
from src.h15_gru_model import GRUBaseline  # noqa: E402
from src.h15_tf2_model import Transformer2LBaseline  # noqa: E402
EXP_OUT = ROOT / "experiments" / "r17_multiarch_function_scaling_v1"
CONFIG_PATH = ROOT / "configs" / "r17_multiarch_function_scaling_v1.json"
MANIFEST_PATH = EXP_OUT / "h17m_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_r17_multiarch_function_scaling_v1"))
VERSION = "r17_multiarch_function_scaling_v1"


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


def adaptive_adam(w, c, opt, gw, gc, lr, clip=1.0):
    norm = math.sqrt(float(np.dot(gw.ravel(), gw.ravel())) + float(np.dot(gc.ravel(), gc.ravel())))
    if not math.isfinite(norm):
        raise FloatingPointError("non-finite grad norm")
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
    targets = {s: data[f"targets_{s}"] for s in ("train", "validation", "test")}
    horizon = int(cfg["horizon"])
    upd, batch, gate, ev, clip = int(cfg["updates"]), int(cfg["batch"]), float(cfg["gate"]), int(cfg["eval_interval"]), float(cfg["clip"])
    lr_arc, lr_torch = float(cfg["learning_rate_arc"]), float(cfg["learning_rate_torch"])
    active_map = {int(k): tuple(int(t) for t in v) for k, v in cfg["active_times_map"].items()}
    (ARCHIVE / "checkpoints").mkdir(parents=True, exist_ok=True)
    (ARCHIVE / "records").mkdir(parents=True, exist_ok=True)
    records = []
    total = len(cfg["architectures"]) * len(cfg["function_counts"]) * len(cfg["model_seeds"])

    def existing_valid(rid):
        rp = ARCHIVE / "records" / f"{rid}.json"
        if rp.is_file():
            rec = json.loads(rp.read_text(encoding="utf-8"))
            ck = ARCHIVE / rec.get("checkpoint", "")
            if rec.get("status") == "ok" and ck.is_file() and raw_hash(ck) == rec.get("checkpoint_sha256"):
                return rec
        return None

    for arch in cfg["architectures"]:
        for k0 in cfg["function_counts"]:
            K = int(k0)
            active = active_map[K]
            y = {s: targets[s][:, :K] for s in ("train", "validation", "test")}
            inv = 1.0 / y["train"].var(axis=0, ddof=0)
            x_arc = {s: embed(raw[s], int(cfg["width_arc"])) for s in ("train", "validation", "test")}
            for seed0 in cfg["model_seeds"]:
                seed = int(seed0)
                rid = f"R17M_{arch}_K{K}_s{seed}"
                old = existing_valid(rid)
                if old is not None:
                    records.append(old)
                    print(f"skip existing {rid}", flush=True)
                    continue
                wall0, cpu0 = time.perf_counter(), time.process_time()
                history = []
                first_gate = None
                if arch == "ARC_N28":
                    width = int(cfg["width_arc"])
                    lr = lr_arc
                    rng = np.random.default_rng(seed + 900000)
                    w = initial_w(width, seed)
                    c = np.zeros((width, 8), dtype=np.float64)
                    opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w), "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}

                    def eval_split(split):
                        nm = nmse(kernel_forward(x_arc[split], w, c, horizon, "A2"), y[split], inv, active)
                        return [float(v) for v in nm]

                    v0 = eval_split("validation")
                    if np.all(np.array(v0) <= gate):
                        first_gate = 0
                    history.append({"update": 0, "val_nmse": v0, "val_pass": bool(np.all(np.array(v0) <= gate))})
                    for step in range(1, upd + 1):
                        idx = rng.integers(0, len(x_arc["train"]), batch)
                        loss, gw, gc = kernel_loss_grad(x_arc["train"][idx], y["train"][idx], w, c, horizon, active, inv, "A2", compute_grad_c=True)
                        if not math.isfinite(float(loss)):
                            raise FloatingPointError("non-finite ARC loss")
                        w, c = adaptive_adam(w, c, opt, gw, gc, lr, clip)
                        if step % ev == 0:
                            vv = eval_split("validation")
                            vp = bool(np.all(np.array(vv) <= gate))
                            history.append({"update": step, "val_nmse": vv, "val_pass": vp})
                            if vp and first_gate is None:
                                first_gate = step
                    fv = eval_split("validation")
                    ft = eval_split("test")
                    ck = ARCHIVE / "checkpoints" / f"{rid}.npz"
                    np.savez_compressed(ck, w=w, c=c, update=np.array(upd, dtype=np.int64))
                    params = int(w.size + c.size)
                    mac = int(horizon * width * width)
                else:
                    torch.manual_seed(seed)
                    lr = lr_torch
                    rng = np.random.default_rng(seed + 900000)
                    if arch == "GRU_H16":
                        hidden = int(cfg["gru_hidden"])
                        model = GRUBaseline(hidden, horizon)
                        params = int(sum(p.numel() for p in model.parameters()))
                        mac = int(horizon * (3 * (2 * hidden + hidden * hidden)) + 3 * hidden + 3)
                    else:
                        dm, ff, nl = int(cfg["tf_d_model"]), int(cfg["tf_ff"]), int(cfg["tf_nlayers"])
                        model = Transformer2LBaseline(dm, int(cfg["tf_nhead"]), ff, horizon, nl)
                        params = int(sum(p.numel() for p in model.parameters()))
                        mac = int(nl * horizon * (4 * dm * dm + 2 * dm * ff) + horizon * 2 * dm + 3 * dm)
                    opt = torch.optim.Adam(model.parameters(), lr=lr)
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
                        if not torch.isfinite(loss):
                            raise FloatingPointError("non-finite torch loss")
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
                    ck = ARCHIVE / "checkpoints" / f"{rid}.pt"
                    torch.save(model.state_dict(), ck)
                cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
                rec = {
                    "run_id": rid, "version": VERSION, "architecture": arch, "function_count": K,
                    "seed": seed, "status": "ok", "updates": upd, "horizon": horizon,
                    "params": params, "analytic_mac_per_example": mac, "learning_rate": lr,
                    "gate": gate, "first_gate_update": first_gate,
                    "first_gate_value": int(first_gate if first_gate is not None else cfg["censored_update_value"]),
                    "final_val_nmse": [float(v) for v in fv], "final_test_nmse": [float(v) for v in ft],
                    "final_val_mean": float(np.mean(fv)), "final_test_mean": float(np.mean(ft)),
                    "final_val_pass": bool(np.all(np.array(fv) <= gate)), "final_test_pass": bool(np.all(np.array(ft) <= gate)),
                    "history": history, "cpu_seconds": cpu, "wall_seconds": wall,
                    "checkpoint": f"checkpoints/{ck.name}", "checkpoint_sha256": raw_hash(ck),
                    "generated_utc": datetime.now(timezone.utc).isoformat(),
                }
                (ARCHIVE / "records" / f"{rid}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
                records.append(rec)
                print(f"[{len(records)}/{total}] {rid} final_pass={rec['final_test_pass']} first_gate={first_gate} test_mean={rec['final_test_mean']:.3e} cpu={cpu:.2f}s", flush=True)
    fields = ["run_id", "architecture", "function_count", "seed", "final_val_pass", "final_test_pass", "final_val_mean", "final_test_mean", "first_gate_update", "first_gate_value", "params", "analytic_mac_per_example", "cpu_seconds", "checkpoint", "checkpoint_sha256"]
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            wr.writerow({k: r.get(k, "") for k in fields})
    summary = {}
    for arch in cfg["architectures"]:
        summary[arch] = {}
        for k0 in cfg["function_counts"]:
            K = int(k0)
            rs = [r for r in records if r["architecture"] == arch and r["function_count"] == K]
            summary[arch][str(K)] = {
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
    for arch in cfg["architectures"]:
        ks = [int(k) for k in cfg["function_counts"]]
        ts = [summary[arch][str(k)]["median_first_gate_value"] for k in ks]
        slopes[arch] = float(np.polyfit(np.log(ks), np.log(ts), 1)[0]) if all(t > 0 for t in ts) else None
    cross_k3 = {arch: {k: summary[arch]["3"][k] for k in ("median_first_gate_value", "median_final_test_mean", "params", "analytic_mac_per_example", "median_cpu_seconds")} for arch in cfg["architectures"]}
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_multiarch_function_count_scaling_pilot",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "new_learning_attempts": 27, "prior_learning_attempts": 2189,
        "cumulative_learning_attempts": 2216, "learning_budget_authorization": cfg["learning_budget_authorization"],
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "summary": summary, "criteria": {"quality_all_configs": bool(quality_all), "function_count_monotone": bool(monotone)},
        "verdict": verdict, "slopes_log_time_vs_log_K": slopes, "cross_architecture_K3": cross_k3,
        "limits": "One hierarchical synthetic polynomial task,3 architectures fixed at one size each with fixed prior-selected lr, K1/2/3 outputs,3 fresh seeds,6000 updates,250-update gate resolution, CPU only; nested targets confound K with identity; NumPy-vs-PyTorch timing confounded; descriptive slopes cannot establish scaling laws or sharing-rate/movement-costs; broad R17/H15/final targets NOT_VERIFIED.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "criteria": analysis["criteria"], "verdict": verdict, "slopes": slopes, "cross_architecture_K3": cross_k3}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
