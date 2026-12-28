"""NNT-lite topology sweep (derived architecture).

Compares communication topologies (full / local / hub / self-only) at fixed
cells, width, inner steps and budget to test whether communication channels
help on the byte-level LM task.
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import torch

from nnt_lite_bytes_v1 import train
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CONFIGS = [
    ("full_r1",    dict(topology="full", rank=1)),
    ("local_r1",   dict(topology="local", rank=1)),
    ("hub_r1",     dict(topology="hub", rank=1)),
    ("self_r1",    dict(topology="self", rank=1)),
    ("full_r4",    dict(topology="full", rank=4)),
]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    n_cells, d, inner, steps, seq, batch = 4, 128, 4, 3000, 64, 16
    lr, lr_min, seed = 0.0005, 0.00005, 0
    summary = []
    for name, kw in CONFIGS:
        tag = f"nnt_sweep_v1_{name}"
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        model = train(data, steps, device, n_cells, d, inner, kw["rank"], kw["topology"],
                      lr, lr_min, batch, seq, seed, schedule="cosine")
        va = evaluate(model, data["val"], batch, seq, device)
        te = evaluate(model, data["test"], batch, seq, device)
        rec = {"study": "nnt_sweep_v1", "name": name, "tag": tag, "n_cells": n_cells, "d": d,
               "inner_steps": inner, "topology": kw["topology"], "rank": kw["rank"],
               "steps": steps, "seq": seq, "batch": batch, "lr": lr, "lr_min": lr_min,
               "seed": seed, "params": model.params(),
               "val_bpc": bpc(va), "test_bpc": bpc(te),
               "wall_seconds": time.time() - t0, "device": str(device),
               "limits": "Derived architecture (NNT-lite). NOT Original ARC; single seed; directional comparison only."}
        summary.append(rec)
        (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']:.4f} test={rec['test_bpc']:.4f} "
              f"params={rec['params']} wall={rec['wall_seconds']:.1f}s ===", flush=True)
    summary.sort(key=lambda r: r["val_bpc"])
    (RESULTS / "nnt_sweep_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"]} for r in summary], indent=2))


if __name__ == "__main__":
    main()