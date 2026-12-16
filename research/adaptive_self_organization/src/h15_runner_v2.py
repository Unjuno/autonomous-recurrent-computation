"""H15/R16 minimal ARC-A2 vs Looped-Transformer pilot runner (6 fresh runs)."""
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

from src.h15_looped_transformer_model import LoopedTransformer  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402

EXP_OUT = ROOT / "experiments" / "h15_looped_tf_pilot_v1"
CONFIG_PATH = ROOT / "configs" / "h15_looped_tf_pilot_v1.json"
MANIFEST_PATH = EXP_OUT / "h15_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h15_looped_tf_v1"))
VERSION = "h15_looped_tf_pilot_v1"


def raw_hash(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def embed(raw, width):
    x = np.zeros((len(raw), width), dtype=np.float64)
    x[:, 0] = 0.5 * raw[:, 0]; x[:, 1] = 0.5 * raw[:, 1]
    return x


def initial_w(width, seed):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(width, width)))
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
        if text_hash(REPO / rel) != info["sha256"]:
            raise SystemExit(f"text hash mismatch {rel}")
    ds = ARCHIVE / manifest["dataset"]["path"]
    if raw_hash(ds) != manifest["dataset"]["sha256_raw"]:
        raise SystemExit("dataset hash mismatch")
    data = dict(np.load(ds, allow_pickle=False))
    width, horizon = int(config["width"]), int(config["horizon"])
    active = tuple(int(v) for v in config["active_times"])
    updates, batch, lr, gate = int(config["updates"]), int(config["batch"]), float(config["learning_rate"]), float(config["gate"])
    ev = int(config["eval_interval"])
    x = {s: embed(data[f"raw_{s}"], width) for s in ("train", "validation", "test")}
    y = {s: data[f"polynomial_{s}"] for s in ("train", "validation", "test")}
    invvar = 1.0 / y["train"].var(axis=0, ddof=0)
    (ARCHIVE / "checkpoints").mkdir(parents=True, exist_ok=True)
    (ARCHIVE / "records").mkdir(parents=True, exist_ok=True)
    records = []

    # Precompute analytic TF MAC estimate (per sample, 6 loops; dense multiply-adds only).
    d, m, nt = int(config["tf_d_model"]), int(config["tf_mlp"]), width
    tf_mac = horizon * (nt * d + nt * nt * d * 2 + nt * d * d + nt * d * d + nt * (d * m + m * d)) + 3 * d
    arc_mac = horizon * width * width

    for model in ("ARC_A2_K1", "LOOPED_TF"):
        for seed in config["model_seeds"]:
            seed = int(seed)
            run_id = f"H15_{model}_s{seed}"
            rec_path = ARCHIVE / "records" / f"{run_id}.json"
            ckpt_existing = ARCHIVE / "checkpoints" / (f"{run_id}.npz" if model == "ARC_A2_K1" else f"{run_id}.pt")
            if rec_path.is_file() and ckpt_existing.is_file():
                rec_old = json.loads(rec_path.read_text(encoding="utf-8"))
                if rec_old.get("status") == "ok" and raw_hash(ckpt_existing) == rec_old.get("checkpoint_sha256"):
                    records.append(rec_old)
                    print(f"[{len(records)}/6] skip existing {run_id}", flush=True)
                    continue
            wall0, cpu0 = time.perf_counter(), time.process_time()
            rng = np.random.default_rng(seed + 900000)
            hist = []
            if model == "ARC_A2_K1":
                w = initial_w(width, seed); c = np.zeros((width, 8), dtype=np.float64)
                opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w), "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}
                def eval_split(split):
                    return [float(v) for v in nmse(kernel_forward(x[split], w, c, horizon, "A2"), y[split], invvar, active)]
                hist.append({"update": 0, "val_nmse": eval_split("validation")})
                for step in range(1, updates + 1):
                    idx = rng.integers(0, len(x["train"]), batch)
                    loss, gw, gc = kernel_loss_grad(x["train"][idx], y["train"][idx], w, c, horizon, active, invvar, "A2")
                    if not math.isfinite(float(loss)):
                        raise FloatingPointError("non-finite ARC loss")
                    w, c = adaptive_adam(w, c, opt, gw, gc, lr)
                    if step % ev == 0:
                        vm = eval_split("validation")
                        hist.append({"update": step, "val_nmse": vm, "val_pass": bool(np.all(np.array(vm) <= gate))})
                final_val = eval_split("validation"); final_test = eval_split("test")
                ckpt = ARCHIVE / "checkpoints" / f"{run_id}.npz"
                np.savez_compressed(ckpt, w=w, c=c, update=np.array(updates, dtype=np.int64))
                n_params = int(w.size + c.size); mac = int(arc_mac)
            else:
                torch.manual_seed(seed + 12345)
                net = LoopedTransformer(nt, d, m, horizon)
                n_params = int(sum(p.numel() for p in net.parameters()))
                mac = int(tf_mac)
                optimizer = torch.optim.Adam(net.parameters(), lr=lr)
                xtr = torch.tensor(x["train"], dtype=torch.float32); ytr = torch.tensor(y["train"], dtype=torch.float32)
                xva = torch.tensor(x["validation"], dtype=torch.float32)
                xte = torch.tensor(x["test"], dtype=torch.float32)
                inv_t = torch.tensor(invvar, dtype=torch.float32)
                def predict_tf(arr):
                    with torch.no_grad():
                        return net(torch.tensor(arr, dtype=torch.float32)).numpy().astype(np.float64)
                hist.append({"update": 0, "val_nmse": [float(v) for v in nmse(predict_tf(x["validation"]), y["validation"], invvar, active)]})
                for step in range(1, updates + 1):
                    idx = rng.integers(0, len(x["train"]), batch)
                    xb = xtr[torch.from_numpy(idx)].requires_grad_(False)
                    yb = ytr[torch.from_numpy(idx)]
                    optimizer.zero_grad()
                    pred = net(xb)
                    loss = (((pred - yb) ** 2) * inv_t).mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError("non-finite TF loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), float(config["clip"]))
                    optimizer.step()
                    if step % ev == 0:
                        vm = [float(v) for v in nmse(predict_tf(x["validation"]), y["validation"], invvar, active)]
                        hist.append({"update": step, "val_nmse": vm, "val_pass": bool(np.all(np.array(vm) <= gate))})
                final_val = [float(v) for v in nmse(predict_tf(x["validation"]), y["validation"], invvar, active)]
                final_test = [float(v) for v in nmse(predict_tf(x["test"]), y["test"], invvar, active)]
                ckpt = ARCHIVE / "checkpoints" / f"{run_id}.pt"
                torch.save(net.state_dict(), ckpt)
            cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
            rec = {"run_id": run_id, "version": VERSION, "model": model, "seed": seed, "status": "ok",
                   "updates": updates, "width": width, "horizon": horizon, "gate": gate,
                   "final_val_nmse": final_val, "final_test_nmse": final_test,
                   "final_val_pass": bool(np.all(np.array(final_val) <= gate)),
                   "final_test_pass": bool(np.all(np.array(final_test) <= gate)),
                   "final_val_mean": float(np.mean(final_val)), "final_test_mean": float(np.mean(final_test)),
                   "history": hist, "params": n_params, "analytic_mac_per_example": mac,
                   "cpu_seconds": cpu, "wall_seconds": wall,
                   "checkpoint": f"checkpoints/{ckpt.name}", "checkpoint_sha256": raw_hash(ckpt),
                   "generated_utc": datetime.now(timezone.utc).isoformat(),
                   "tf_analytic_note": "LOOPED_TF analytic MAC is approximate dense multiply-add count; attention softmax/elementwise excluded"}
            (ARCHIVE / "records" / f"{run_id}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            records.append(rec)
            print(f"[{len(records)}/6] {run_id} val_pass={rec['final_val_pass']} test_pass={rec['final_test_pass']} "
                  f"test_mean={rec['final_test_mean']:.3e} params={n_params} cpu={cpu:.2f}s", flush=True)

    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["run_id", "model", "seed", "final_val_pass", "final_test_pass",
                                             "final_val_mean", "final_test_mean", "params", "analytic_mac_per_example",
                                             "cpu_seconds", "wall_seconds", "checkpoint", "checkpoint_sha256"])
        wr.writeheader()
        for r in records:
            wr.writerow({k: (f"{r[k]:.17g}" if isinstance(r[k], float) else r[k]) for k in wr.fieldnames})
    arc = [r for r in records if r["model"] == "ARC_A2_K1"]; tf = [r for r in records if r["model"] == "LOOPED_TF"]
    arc_pass = int(sum(r["final_test_pass"] for r in arc)); tf_pass = int(sum(r["final_test_pass"] for r in tf))
    arc_med = float(statistics.median([r["final_test_mean"] for r in arc]))
    tf_med = float(statistics.median([r["final_test_mean"] for r in tf]))
    arc_params = arc[0]["params"]; tf_params = tf[0]["params"]
    arc_cpu = float(statistics.median([r["cpu_seconds"] for r in arc]))
    tf_cpu = float(statistics.median([r["cpu_seconds"] for r in tf]))
    supported = bool(arc_pass >= tf_pass and arc_med <= tf_med and arc_params <= tf_params)
    verdict = "H15_PILOT_ARC_PARAM_EFFICIENT_SUPPORTED" if supported else "H15_PILOT_ARC_PARAM_EFFICIENT_NOT_SUPPORTED"
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_baseline_pilot",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": config,
        "new_learning_attempts": 6, "prior_learning_attempts": 1337,
        "cumulative_learning_attempts": 1343, "global_learning_run_cap": 2000,
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "models": {
            "ARC_A2_K1": {"final_val_pass_count": int(sum(r["final_val_pass"] for r in arc)),
                          "final_test_pass_count": arc_pass, "median_final_test_mean": arc_med,
                          "params": arc_params, "analytic_mac_per_example": arc[0]["analytic_mac_per_example"],
                          "median_cpu_seconds": arc_cpu,
                          "median_wall_seconds": float(statistics.median([r["wall_seconds"] for r in arc]))},
            "LOOPED_TF": {"final_val_pass_count": int(sum(r["final_val_pass"] for r in tf)),
                          "final_test_pass_count": tf_pass, "median_final_test_mean": tf_med,
                          "params": tf_params, "analytic_mac_per_example": tf[0]["analytic_mac_per_example"],
                          "median_cpu_seconds": tf_cpu,
                          "median_wall_seconds": float(statistics.median([r["wall_seconds"] for r in tf]))},
        },
        "criteria": {"arc_pass_ge_tf": bool(arc_pass >= tf_pass), "arc_nmse_le_tf": bool(arc_med <= tf_med),
                     "arc_params_le_tf": bool(arc_params <= tf_params)},
        "verdict": verdict,
        "limits": ("One synthetic polynomial task, three fresh seeds, 6000 updates, one CPU thread, one minimal untuned Looped-Transformer design; "
                   "CPU timing is NumPy-vs-PyTorch implementation-confounded and is not an efficiency gate; no Transformer/Mamba/RWKV/RNN sweep, "
                   "no language, no GPU/FLOP matching, no broad H15/R16 superiority or final-target claim."),
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(analysis, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
