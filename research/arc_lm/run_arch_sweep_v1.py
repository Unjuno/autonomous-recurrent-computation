"""Architecture + optimization sweep for the byte-level step-LM (derived).

Tests parameter-efficiency architectures (factorized / identity+low-rank
transition operator, RMSNorm, residual, tied embedding/head) and an LR /
batch / sequence-length sweep.  Each arm is a 2,000-step relative comparison.
"""
from __future__ import annotations
import json
import math
import time
from pathlib import Path
import torch

from arc_step_lm_bytes_arch_v1 import train_arch
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

# name, kwargs
CONFIGS = [
    # architecture variants at w512
    ("w512_rmsnorm",        dict(width=512, param="dense", norm="rms")),
    ("w512_residual",       dict(width=512, param="dense", residual=True)),
    ("w512_tie",            dict(width=512, param="dense", tie=True)),
    ("w512_lowrank_r256",   dict(width=512, param="lowrank", rank=256)),
    ("w512_lowrank_r128",   dict(width=512, param="lowrank", rank=128)),
    ("w512_lowrank_r64",    dict(width=512, param="lowrank", rank=64)),
    ("w512_lowrank_r32",    dict(width=512, param="lowrank", rank=32)),
    ("w512_idlowrank_r128", dict(width=512, param="identity_lowrank", rank=128)),
    ("w512_idlowrank_r64",  dict(width=512, param="identity_lowrank", rank=64)),
    # LR sweep at w256
    ("w256_lr1e-4",         dict(width=256, lr=0.0001, lr_min=0.00001)),
    ("w256_lr2.5e-4",       dict(width=256, lr=0.00025, lr_min=0.000025)),
    ("w256_lr5e-4",         dict(width=256, lr=0.0005, lr_min=0.00005)),
    ("w256_lr1e-3",         dict(width=256, lr=0.001, lr_min=0.0001)),
    ("w256_lr2e-3",         dict(width=256, lr=0.002, lr_min=0.0002)),
    # sequence length / batch at w256
    ("w256_seq32",          dict(width=256, seq=32)),
    ("w256_seq128",         dict(width=256, seq=128)),
    ("w256_batch32",        dict(width=256, batch=32)),
    ("w256_batch8",         dict(width=256, batch=8)),
]

DEFAULTS = dict(steps=2000, seq=64, batch=16, lr=0.0005, lr_min=0.00005, seed=0,
                schedule="cosine", param="dense", rank=128, norm="none",
                residual=False, tie=False, activation="gelu", feedback=1.0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, kw in CONFIGS:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"arch_sweep_v1_{name}"
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            model = train_arch(data, cfg["steps"], device,
                               width=cfg["width"], inner=cfg.get("inner", 2),
                               lr=cfg["lr"], lr_min=cfg["lr_min"], batch=cfg["batch"],
                               seq=cfg["seq"], seed=cfg["seed"], schedule=cfg["schedule"],
                               param=cfg["param"], rank=cfg["rank"], norm=cfg["norm"],
                               residual=cfg["residual"], tie=cfg["tie"],
                               activation=cfg["activation"], feedback=cfg["feedback"],
                               verbose=False)
            va = evaluate(model, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(model, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "arch_sweep_v1", "name": name, "tag": tag, **cfg,
                   "inner_steps": cfg.get("inner", 2),
                   "params": model.params(), "mac_per_token_approx": model.mac_per_token(),
                   "val_bpc": bpc(va), "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None}
        except Exception as exc:  # keep the sweep going
            rec = {"study": "arch_sweep_v1", "name": name, "tag": tag, **cfg,
                   "inner_steps": cfg.get("inner", 2), "params": None,
                   "mac_per_token_approx": None, "val_bpc": None, "test_bpc": None,
                   "wall_seconds": time.time() - t0, "device": str(device),
                   "error": repr(exc)}
        summary.append(rec)
        (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} "
              f"params={rec['params']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)
    ok = [r for r in summary if isinstance(r.get("val_bpc"), (int, float)) and not math.isnan(r["val_bpc"])]
    ok.sort(key=lambda r: r["val_bpc"])
    (RESULTS / "arch_sweep_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"], "mac": r["mac_per_token_approx"]} for r in ok], indent=2))


if __name__ == "__main__":
    main()