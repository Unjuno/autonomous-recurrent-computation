"""Hyperparameter exploration sweep for the byte-level step-LM (derived).

Runs a compact set of configurations at a fixed short budget so relative effects
can be ranked before promoting promising settings to longer runs.
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import torch

from arc_step_lm_bytes_hp_v1 import train_hp
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CONFIGS = [
    ("baseline",            dict()),
    ("warmup10pct",         dict(warmup=200)),
    ("adamw_wd0.01",        dict(adamw=True, weight_decay=0.01)),
    ("adamw_wd0.001",       dict(adamw=True, weight_decay=0.001)),
    ("linear",              dict(schedule="linear")),
    ("invsqrt",             dict(schedule="invsqrt")),
    ("onecycle",            dict(schedule="onecycle")),
    ("relu2",               dict(activation="relu2")),
    ("swish",               dict(activation="swish")),
    ("init0.5",             dict(init_scale=0.5)),
    ("init1.5",             dict(init_scale=1.5)),
    ("noclip",              dict(clip=0.0)),
]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    width, inner, steps, seq, batch = 512, 2, 2000, 64, 16
    lr, lr_min = 0.0005, 0.00005
    seed = 0
    summary = []
    for name, kw in CONFIGS:
        tag = f"hp_sweep_v1_w{width}_{name}"
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        model = train_hp(data, steps, device, width, inner, lr, lr_min, batch, seq, seed, **kw)
        va = evaluate(model, data["val"], batch, seq, device)
        te = evaluate(model, data["test"], batch, seq, device)
        rec = {"study": "hp_sweep_v1", "name": name, "tag": tag, "width": width, "inner": inner,
               "steps": steps, "seq": seq, "batch": batch, "lr": lr, "lr_min": lr_min, "seed": seed,
               "config": {k: v for k, v in kw.items()}, "params": model.params(),
               "val_bpc": bpc(va), "test_bpc": bpc(te),
               "wall_seconds": time.time() - t0, "device": str(device)}
        summary.append(rec)
        (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']:.4f} test={rec['test_bpc']:.4f} "
              f"wall={rec['wall_seconds']:.1f}s ===", flush=True)
    summary.sort(key=lambda r: r["val_bpc"])
    (RESULTS / "hp_sweep_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"]} for r in summary], indent=2))


if __name__ == "__main__":
    main()