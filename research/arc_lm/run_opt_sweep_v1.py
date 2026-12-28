"""Sweep of parameter-space optimizers (Muon / periodic orthogonalization) at w512."""
from __future__ import annotations
import json
import math
import time
from pathlib import Path
import torch

from opt_experiments_v1 import train_opt
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CONFIGS = [
    ("adam_control",    dict(optimizer="adam")),
    ("orth_e10",        dict(optimizer="adam", orth_every=10)),
    ("orth_e25",        dict(optimizer="adam", orth_every=25)),
    ("orth_e50",        dict(optimizer="adam", orth_every=50)),
    ("muon_0.002",      dict(optimizer="muon", muon_lr=0.002)),
    ("muon_0.005",      dict(optimizer="muon", muon_lr=0.005)),
    ("muon_0.01",       dict(optimizer="muon", muon_lr=0.01)),
    ("muon_0.02",       dict(optimizer="muon", muon_lr=0.02)),
    ("muon_0.05",       dict(optimizer="muon", muon_lr=0.05)),
    ("muon_0.01_m09",   dict(optimizer="muon", muon_lr=0.01, momentum=0.9)),
    ("muon_0.01_rms",   dict(optimizer="muon", muon_lr=0.01, norm="rms")),
    ("muon_0.02_rms",   dict(optimizer="muon", muon_lr=0.02, norm="rms")),
]

DEFAULTS = dict(width=512, inner=2, steps=2000, seq=64, batch=16, lr=0.0005,
                lr_min=0.00005, seed=0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, kw in CONFIGS:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"opt_sweep_v1_{name}"
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            m = train_opt(data, cfg["steps"], device, width=cfg["width"], inner=cfg["inner"],
                          lr=cfg["lr"], lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                          seed=cfg["seed"], optimizer=cfg.get("optimizer", "adam"),
                          muon_lr=cfg.get("muon_lr", 0.01), momentum=cfg.get("momentum", 0.95),
                          orth_every=cfg.get("orth_every", 0), norm=cfg.get("norm", "none"),
                          verbose=False)
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "opt_sweep_v1", "name": name, "tag": tag, **cfg,
                   "params": m.params(), "val_bpc": bpc(va), "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None}
        except Exception as exc:
            rec = {"study": "opt_sweep_v1", "name": name, "tag": tag, **cfg,
                   "params": None, "val_bpc": None, "test_bpc": None,
                   "wall_seconds": time.time() - t0, "device": str(device), "error": repr(exc)}
        summary.append(rec)
        (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} err={rec['error']} "
              f"wall={rec['wall_seconds']:.0f}s ===", flush=True)
    ok = [r for r in summary if isinstance(r.get("val_bpc"), (int, float)) and not math.isnan(r["val_bpc"])]
    ok.sort(key=lambda r: r["val_bpc"])
    (RESULTS / "opt_sweep_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"]} for r in ok], indent=2))


if __name__ == "__main__":
    main()