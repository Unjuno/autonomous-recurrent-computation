"""H15/R16 tuned TF pilot runner (ARC N14/N28 vs Looped TF N28-D8; 9 fresh runs)."""
from __future__ import annotations
import csv, hashlib, json, math, os, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import torch  # noqa: E402
torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path: sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from src.h15_looped_transformer_model import LoopedTransformer  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402

EXP_OUT = ROOT / "experiments" / "h15_multiarch_v1"
CONFIG_PATH = ROOT / "configs" / "h15_multiarch_v1.json"
MANIFEST_PATH = EXP_OUT / "h15ma_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h15_multiarch_v1"))
VERSION = "h15_multiarch_v1"


def raw_hash(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def embed(raw, width):
    x = np.zeros((len(raw), width), dtype=np.float64); x[:, 0] = 0.5 * raw[:, 0]; x[:, 1] = 0.5 * raw[:, 1]
    return x


def initial_w(width, seed):
    rng = np.random.default_rng(seed); q, r = np.linalg.qr(rng.normal(size=(width, width)))
    return q * np.where(np.diag(r) >= 0, 1.0, -1.0)


def adaptive_adam(w, c, opt, gw, gc, lr):
    norm = math.sqrt(float(np.dot(gw.ravel(), gw.ravel())) + float(np.dot(gc.ravel(), gc.ravel())))
    sc = min(1.0, 1.0 / max(norm, 1e-12)); t = opt["step"] + 1
    g_w, g_c = gw * sc, gc * sc
    m_w = 0.9 * opt["m_w"] + 0.1 * g_w; v_w = 0.999 * opt["v_w"] + 0.001 * g_w * g_w
    nw = w - lr * (m_w / (1 - 0.9 ** t)) / (np.sqrt(v_w / (1 - 0.999 ** t)) + 1e-8)
    m_c = 0.9 * opt["m_c"] + 0.1 * g_c; v_c = 0.999 * opt["v_c"] + 0.001 * g_c * g_c
    nc = c - lr * (m_c / (1 - 0.9 ** t)) / (np.sqrt(v_c / (1 - 0.999 ** t)) + 1e-8)
    opt.update(m_w=m_w, v_w=v_w, m_c=m_c, v_c=v_c, step=t)
    return nw, nc


def nmse(pred, target, invvar, active):
    cols = list(range(pred.shape[1])) if pred.shape[1] == len(active) else list(active)
    r = pred[:, cols] - target
    return np.mean(r * r, axis=0) * invvar


def main() -> int:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel, info in manifest["text_files"].items():
        if text_hash(REPO / rel) != info["sha256"]: raise SystemExit(f"text hash mismatch {rel}")
    ds = ARCHIVE / manifest["dataset"]["path"]
    if raw_hash(ds) != manifest["dataset"]["sha256_raw"]: raise SystemExit("dataset hash mismatch")
    data = dict(np.load(ds, allow_pickle=False))
    horizon, active = int(config["horizon"]), tuple(int(v) for v in config["active_times"])
    updates, batch, lr, gate, ev = int(config["updates"]), int(config["batch"]), float(config["learning_rate"]), float(config["gate"]), int(config["eval_interval"])
    y = {s: data[f"polynomial_{s}"] for s in ("train", "validation", "test")}
    invvar = 1.0 / y["train"].var(axis=0, ddof=0)
    (ARCHIVE / "checkpoints").mkdir(parents=True, exist_ok=True); (ARCHIVE / "records").mkdir(parents=True, exist_ok=True)
    records = []
    for spec in config["models"]:
        for seed in config["model_seeds"]:
            seed = int(seed); name = spec["name"]; width = int(spec["width"])
            x = {s: embed(data[f"raw_{s}"], width) for s in ("train", "validation", "test")}
            run_id = f"H15MA_{name}_s{seed}"; wall0, cpu0 = time.perf_counter(), time.process_time()
            rng = np.random.default_rng(seed + 900000); hist = []
            if spec["kind"] == "ARC":
                w = initial_w(width, seed); c = np.zeros((width, 8), dtype=np.float64)
                opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w), "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}
                def evsplit(split): return [float(v) for v in nmse(kernel_forward(x[split], w, c, horizon, "A2"), y[split], invvar, active)]
                hist.append({"update": 0, "val_nmse": evsplit("validation")})
                for step in range(1, updates + 1):
                    idx = rng.integers(0, len(x["train"]), batch)
                    loss, gw, gc = kernel_loss_grad(x["train"][idx], y["train"][idx], w, c, horizon, active, invvar, "A2")
                    if not math.isfinite(float(loss)): raise FloatingPointError("non-finite ARC loss")
                    w, c = adaptive_adam(w, c, opt, gw, gc, lr)
                    if step % ev == 0:
                        vm = evsplit("validation"); hist.append({"update": step, "val_nmse": vm, "val_pass": bool(np.all(np.array(vm) <= gate))})
                final_val = evsplit("validation"); final_test = evsplit("test")
                ckpt = ARCHIVE / "checkpoints" / f"{run_id}.npz"; np.savez_compressed(ckpt, w=w, c=c, update=np.array(updates, dtype=np.int64))
                n_params = int(w.size + c.size); mac = horizon * width * width
            else:
                d, m = int(spec["d_model"]), int(spec["mlp"])
                tf_mac = horizon * (width * d + width * width * d * 2 + width * d * d * 2 + width * (d * m + m * d)) + 3 * d
                torch.manual_seed(seed + 12345); net = LoopedTransformer(width, d, m, horizon)
                n_params = int(sum(p.numel() for p in net.parameters())); mac = int(tf_mac)
                opt = torch.optim.Adam(net.parameters(), lr=float(spec.get("lr", lr)))
                xtr = torch.tensor(x["train"], dtype=torch.float32); ytr = torch.tensor(y["train"], dtype=torch.float32); inv_t = torch.tensor(invvar, dtype=torch.float32)
                def pred_tf(arr):
                    with torch.no_grad(): return net(torch.tensor(arr, dtype=torch.float32)).numpy().astype(np.float64)
                hist.append({"update": 0, "val_nmse": [float(v) for v in nmse(pred_tf(x["validation"]), y["validation"], invvar, active)]})
                for step in range(1, updates + 1):
                    idx = rng.integers(0, len(x["train"]), batch)
                    xb = xtr[torch.from_numpy(idx)]; yb = ytr[torch.from_numpy(idx)]
                    opt.zero_grad(); loss = (((net(xb) - yb) ** 2) * inv_t).mean()
                    if not torch.isfinite(loss): raise FloatingPointError("non-finite TF loss")
                    loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), float(config["clip"])); opt.step()
                    if step % ev == 0:
                        vm = [float(v) for v in nmse(pred_tf(x["validation"]), y["validation"], invvar, active)]
                        hist.append({"update": step, "val_nmse": vm, "val_pass": bool(np.all(np.array(vm) <= gate))})
                final_val = [float(v) for v in nmse(pred_tf(x["validation"]), y["validation"], invvar, active)]
                final_test = [float(v) for v in nmse(pred_tf(x["test"]), y["test"], invvar, active)]
                ckpt = ARCHIVE / "checkpoints" / f"{run_id}.pt"; torch.save(net.state_dict(), ckpt)
            cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
            rec = {"run_id": run_id, "version": VERSION, "model": name, "kind": spec["kind"], "spec": spec, "seed": seed,
                   "status": "ok", "updates": updates, "width": width, "horizon": horizon, "gate": gate,
                   "final_val_nmse": final_val, "final_test_nmse": final_test,
                   "final_val_pass": bool(np.all(np.array(final_val) <= gate)), "final_test_pass": bool(np.all(np.array(final_test) <= gate)),
                   "final_val_mean": float(np.mean(final_val)), "final_test_mean": float(np.mean(final_test)),
                   "history": hist, "params": n_params, "analytic_mac_per_example": mac,
                   "cpu_seconds": cpu, "wall_seconds": wall, "checkpoint": f"checkpoints/{ckpt.name}",
                   "checkpoint_sha256": raw_hash(ckpt), "generated_utc": datetime.now(timezone.utc).isoformat()}
            (ARCHIVE / "records" / f"{run_id}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            records.append(rec)
            print(f"[{len(records)}/9] {run_id} pass={rec['final_test_pass']} mean={rec['final_test_mean']:.3e} params={n_params} cpu={cpu:.2f}s", flush=True)
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = ["run_id", "model", "seed", "final_val_pass", "final_test_pass", "final_val_mean", "final_test_mean", "params", "analytic_mac_per_example", "cpu_seconds", "wall_seconds", "checkpoint", "checkpoint_sha256"]
        wr = csv.DictWriter(fh, fieldnames=fields); wr.writeheader()
        for r in records: wr.writerow({k: (f"{r[k]:.17g}" if isinstance(r[k], float) else r[k]) for k in fields})
    names = [m["name"] for m in config["models"]]
    summ = {}
    for name in names:
        rs = [r for r in records if r["model"] == name]
        summ[name] = {"n": len(rs), "final_val_pass_count": int(sum(r["final_val_pass"] for r in rs)),
                      "final_test_pass_count": int(sum(r["final_test_pass"] for r in rs)),
                      "median_final_test_mean": float(statistics.median([r["final_test_mean"] for r in rs])),
                      "median_final_val_mean": float(statistics.median([r["final_val_mean"] for r in rs])),
                      "params": rs[0]["params"], "analytic_mac_per_example": rs[0]["analytic_mac_per_example"],
                      "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
                      "median_wall_seconds": float(statistics.median([r["wall_seconds"] for r in rs]))}
    pairs = [("ARC_N14", "LOOPED_TF_N14_D4"), ("ARC_N28", "LOOPED_TF_N28_D8")]
    pair_results = {}
    quality_ok = True; param_mac_ok = True
    for a, tf in pairs:
        sa, st = summ[a], summ[tf]
        q = bool(sa["final_test_pass_count"] >= st["final_test_pass_count"] and sa["median_final_test_mean"] <= st["median_final_test_mean"])
        pm = bool(q and sa["params"] <= st["params"] and sa["analytic_mac_per_example"] <= st["analytic_mac_per_example"])
        pair_results[a + "_vs_" + tf] = {"quality_dominance": q, "param_mac_efficiency": pm,
            "delta_params": sa["params"] - st["params"], "delta_mac": sa["analytic_mac_per_example"] - st["analytic_mac_per_example"]}
        quality_ok = quality_ok and q; param_mac_ok = param_mac_ok and pm
    analysis = {"study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_multiarch_scaling_pilot",
                "generated_utc": datetime.now(timezone.utc).isoformat(), "config": config,
                "new_learning_attempts": 12, "prior_learning_attempts": 1385,
                "cumulative_learning_attempts": 1397, "global_learning_run_cap": 2000,
                "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
                "models": summ, "pairs": pair_results,
                "h15_quality_verdict": "H15_MULTIARCH_QUALITY_SUPPORTED" if quality_ok else "H15_MULTIARCH_QUALITY_NOT_SUPPORTED",
                "h15_param_mac_verdict": "H15_MULTIARCH_PARAM_MAC_EFFICIENCY_SUPPORTED" if param_mac_ok else "H15_MULTIARCH_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED",
                "r17_cross_width_descriptive": {"ARC_N28_over_N14_median_test_mean": float(summ["ARC_N28"]["median_final_test_mean"] / summ["ARC_N14"]["median_final_test_mean"]),
                                               "TF_N28_over_N14_median_test_mean": float(summ["LOOPED_TF_N28_D8"]["median_final_test_mean"] / summ["LOOPED_TF_N14_D4"]["median_final_test_mean"])},
                "limits": "One synthetic task, 2 widths, 3 fresh seeds, 6000 updates, CPU single thread; old validation-chosen LRs (ARC 0.001, TF 0.003); minimal untuned TF backbone; no architecture/depth tuning, Transformer/Mamba/RWKV/RNN, language, GPU/FLOP matching; CPU timing NumPy-vs-PyTorch confounded; no broad H15/R16/R17 superiority or scaling-law/final-target claim."}
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(analysis, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
