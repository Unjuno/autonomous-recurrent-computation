"""Hyperparameter / component tuning for multi-matrix dense step-LM (derived).

Base architecture: K4 M3 D240, full untied I/O, RMSNorm, GELU, feedback 1.0,
cosine Adam lr 5e-4 -> 5e-5, clip 1.0, 2000 steps (seed0).
Sweeps lr, activation, feedback, clip, and norm on the same base config.
All configs stay within the target params/MAC budgets (same param count except
norm kind; norm none drops gamma).
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import torch

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from fast_graph_train_v1 import train_model_fast
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

BASE = dict(D=240, n_mats=3, inner=4, norm="rms", activation="gelu",
            feedback=1.0, lr=0.0005, lr_min=0.00005, clip=1.0)
CONFIGS = [
    ("lr7e-4", dict(lr=0.0007, lr_min=0.00007)),
    ("lr1e-3", dict(lr=0.001, lr_min=0.0001)),
    ("lr3e-4", dict(lr=0.0003, lr_min=0.00003)),
    ("swish", dict(activation="swish")),
    ("relu2", dict(activation="relu2")),
    ("feedback0", dict(feedback=0.0)),
    ("clip2", dict(clip=2.0)),
    ("norm_layer", dict(norm="layer")),
    ("norm_none", dict(norm="none")),
]
DEFAULTS = dict(steps=2000, seq=64, batch=16, seed=0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, over in CONFIGS:
        cfg = dict(BASE)
        cfg.update(over)
        cfg.update(DEFAULTS)
        cfg_arch = {k: cfg[k] for k in ("D", "n_mats", "inner", "norm", "activation", "feedback")}
        tag = f"mm_tuning_v1_{name}"
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            torch.manual_seed(cfg["seed"])
            m = MultiMatrixStepLM(data["vocab"], D=cfg_arch["D"], n_mats=cfg_arch["n_mats"],
                                  inner_steps=cfg_arch["inner"], norm=cfg_arch["norm"],
                                  seed=cfg["seed"], feedback=cfg_arch["feedback"],
                                  activation=cfg_arch["activation"]).to(device)
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=500)
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            mac = m.mac_per_token()
            rec = {"study": "mm_tuning_v1", "name": name, "tag": tag, **cfg,
                   "trainer": "cuda_graph_v1",
                   "params": m.params(), "mac_per_token_approx": mac,
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(mac <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived architecture (cycled independent dense transitions, full untied I/O) tuning; NOT Original ARC; single seed; short-horizon comparison."}
        except Exception as exc:
            rec = {"study": "mm_tuning_v1", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        summary.append(rec)
        (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} "
              f"params={rec['params']} mac={rec['mac_per_token_approx']} err={rec['error']} "
              f"wall={rec['wall_seconds']:.0f}s ===", flush=True)
    ok = [r for r in summary if isinstance(r.get("val_bpc"), (int, float))]
    ok.sort(key=lambda r: r["val_bpc"])
    (RESULTS / "mm_tuning_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"], "mac": r["mac_per_token_approx"],
                       "within": r.get("within_target_params") and r.get("within_target_mac"),
                       "wall": round(r["wall_seconds"])} for r in ok], indent=2))


if __name__ == "__main__":
    main()
