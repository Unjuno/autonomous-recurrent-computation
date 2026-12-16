"""H11/R14/R15 token-I/O parity prototype runner (3 fresh runs)."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys, time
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
from src.h11_token_parity_model_v2 import TokenParityRNN  # noqa: E402

EXP_OUT = ROOT / "experiments" / "h11_last_token_v1"
CONFIG_PATH = ROOT / "configs" / "h11_last_token_v1.json"
MANIFEST_PATH = EXP_OUT / "h11_last_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_last_token_v1"))
VERSION = "h11_last_token_v1"


def raw_hash(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def metrics(logits, target):
    logits = np.asarray(logits); target = np.asarray(target)
    acc = float(np.mean((logits >= 0).astype(np.float64) == (target > 0).astype(np.float64)))
    mse = float(np.mean((logits - target) ** 2))
    return acc, mse


def main() -> int:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel, info in manifest["text_files"].items():
        if text_hash(REPO / rel) != info["sha256"]: raise SystemExit(f"text hash mismatch {rel}")
    ds = ARCHIVE / manifest["dataset"]["path"]
    if raw_hash(ds) != manifest["dataset"]["sha256_raw"]: raise SystemExit("dataset hash mismatch")
    data = dict(np.load(ds, allow_pickle=False))
    (ARCHIVE / "checkpoints").mkdir(parents=True, exist_ok=True); (ARCHIVE / "records").mkdir(parents=True, exist_ok=True)
    xtr = torch.tensor(data["train_tokens"], dtype=torch.long); ytr = torch.tensor(data["train_target"], dtype=torch.float32)
    xva = torch.tensor(data["val_tokens"], dtype=torch.long)
    updates, batch, lr, ev, gate = int(config["updates"]), int(config["batch"]), float(config["learning_rate"]), int(config["eval_interval"]), 0.90
    records = []
    for seed in config["model_seeds"]:
        seed = int(seed); run_id = f"H11LT_s{seed}"; wall0, cpu0 = time.perf_counter(), time.process_time()
        torch.manual_seed(seed); net = TokenParityRNN(int(config["width"]));
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        rng = np.random.default_rng(seed + 900000); hist = []
        def pred_tokens(x): 
            with torch.no_grad(): return net(x).numpy()
        def eval_len(L):
            x = torch.tensor(data[f"test_tokens_{L}"], dtype=torch.long)
            return metrics(pred_tokens(x), data[f"test_target_{L}"])
        hist.append({"update": 0, "val": metrics(pred_tokens(xva), data["val_target"])})
        for step in range(1, updates + 1):
            idx = rng.integers(0, len(xtr), batch)
            xb = xtr[torch.from_numpy(idx)]; yb = ytr[torch.from_numpy(idx)]
            opt.zero_grad(); loss = ((net(xb) - yb) ** 2).mean()
            if not torch.isfinite(loss): raise FloatingPointError("non-finite loss")
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), float(config["clip"])); opt.step()
            if step % ev == 0:
                va, vm = metrics(pred_tokens(xva), data["val_target"])
                hist.append({"update": step, "val_acc": va, "val_mse": vm})
        val_acc, val_mse = metrics(pred_tokens(xva), data["val_target"])
        final_test = {str(L): {"acc": eval_len(L)[0], "mse": eval_len(L)[1]} for L in config["test_lengths"]}
        ckpt = ARCHIVE / "checkpoints" / f"{run_id}.pt"; torch.save(net.state_dict(), ckpt)
        cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
        rec = {"run_id": run_id, "version": VERSION, "seed": seed, "status": "ok", "width": int(config["width"]),
               "updates": updates, "params": int(net.W.numel() + net.E.numel()),
               "final_val_acc": val_acc, "final_val_mse": val_mse, "final_val_pass": bool(val_acc >= gate),
               "final_test": final_test, "history": hist, "cpu_seconds": cpu, "wall_seconds": wall,
               "checkpoint": f"checkpoints/{run_id}.pt", "checkpoint_sha256": raw_hash(ckpt),
               "generated_utc": datetime.now(timezone.utc).isoformat()}
        (ARCHIVE / "records" / f"{run_id}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        records.append(rec)
        print(f"[{len(records)}/3] {run_id} val_acc={val_acc:.3f} test_acc=" + ",".join(f"{L}:{rec['final_test'][str(L)]['acc']:.3f}" for L in config["test_lengths"]), flush=True)
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = ["run_id", "seed", "final_val_acc", "final_val_mse", "final_val_pass"] + [f"acc_L{L}" for L in config["test_lengths"]] + ["cpu_seconds", "checkpoint", "checkpoint_sha256"]
        wr = csv.DictWriter(fh, fieldnames=fields); wr.writeheader()
        for r in records:
            row = {k: r[k] for k in ["run_id", "seed", "final_val_acc", "final_val_mse", "final_val_pass", "cpu_seconds", "checkpoint", "checkpoint_sha256"]}
            for L in config["test_lengths"]: row[f"acc_L{L}"] = r["final_test"][str(L)]["acc"]
            wr.writerow(row)
    learned = bool(all(r["final_val_acc"] >= gate for r in records))
    med = {str(L): float(statistics.median([r["final_test"][str(L)]["acc"] for r in records])) for L in config["test_lengths"]}
    if learned:
        gen = bool(med["32"] >= 0.80 and med["64"] >= 0.70 and med["128"] >= 0.65)
        verdict = "H11_LAST_TOKEN_LENGTH_GENERALIZATION_SUPPORTED" if gen else "H11_LAST_TOKEN_LENGTH_GENERALIZATION_NOT_SUPPORTED"
    else:
        verdict = "H11_LAST_TOKEN_NOT_LEARNED"
    analysis = {"study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_token_io_prototype",
                "generated_utc": datetime.now(timezone.utc).isoformat(), "config": config,
                "new_learning_attempts": 3, "prior_learning_attempts": 1364, "cumulative_learning_attempts": 1367, "global_learning_run_cap": 2000,
                "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
                "per_seed_final_val_acc": [r["final_val_acc"] for r in records],
                "median_test_accuracy": med,
                "median_test_mse": {str(L): float(statistics.median([r["final_test"][str(L)]["mse"] for r in records])) for L in config["test_lengths"]},
                "learned": learned, "verdict": verdict,
                "limits": "Binary parity only; tiny width 14 fixed-state token-I/O prototype with fixed readout; one data seed/3 model seeds; no natural language, vocab output, KV-cache baseline, memory-capacity bound or broad H11/R14/R15 claim. Fixed piecewise-quadratic arc/core phi reimplemented in torch (no bias)."}
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(analysis, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
