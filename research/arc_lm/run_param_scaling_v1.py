"""Parameter-based scaling experiments (derived architectures).

The transformer story scales by stacking blocks (depth).  Here the recurrence
and communication parameters are the object of optimization: same parameter
budget, change the number of recurrence steps (inner), feedback, or split the
state into multiple communicating cells (NNT).  Records params and an
approximate MAC-per-token estimate to expose parameter efficiency.
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import torch

from arc_step_lm_bytes_hp_v1 import train_hp
from nnt_lite_bytes_v1 import train as train_nnt
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def approx_mac_steplm(width, inner):
    return inner * width * width


def approx_mac_nnt(n, d, inner, rank):
    return inner * (n * n * d + n * d * d + 2 * n * n * rank * d)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    steps, seq, batch, lr, lr_min, seed = 2000, 64, 16, 0.0005, 0.00005, 0
    summary = []

    def log_step(name, kind, rec):
        rec["name"] = name
        rec["kind"] = kind
        rec["steps"] = steps
        rec["seq"] = seq
        rec["batch"] = batch
        rec["seed"] = seed
        summary.append(rec)
        tag = f"param_scaling_v1_{name}"
        rec["tag"] = tag
        (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name}: val={rec['val_bpc']:.4f} test={rec['test_bpc']:.4f} "
              f"params={rec['params']} wall={rec['wall_seconds']:.1f}s ===", flush=True)

    # 1) recurrence depth (inner steps) at fixed parameters
    for inner in (1, 2, 4, 8):
        t0 = time.time()
        print(f"--- inner={inner} start ---", flush=True)
        m = train_hp(data, steps, device, 256, inner, lr, lr_min, batch, seq, seed,
                     schedule="cosine", verbose=False)
        va = evaluate(m, data["val"], batch, seq, device)
        te = evaluate(m, data["test"], batch, seq, device)
        log_step(f"inner{inner}_w256", "inner_scaling",
                 {"width": 256, "inner": inner, "feedback": 1.0, "params": m.params(),
                  "mac_per_token_approx": approx_mac_steplm(256, inner),
                  "val_bpc": bpc(va), "test_bpc": bpc(te),
                  "wall_seconds": time.time() - t0, "device": str(device)})

    # 2) feedback scaling at fixed parameters
    for fb in (0.0, 0.5, 1.0, 2.0):
        t0 = time.time()
        print(f"--- feedback={fb} start ---", flush=True)
        m = train_hp(data, steps, device, 256, 2, lr, lr_min, batch, seq, seed,
                     schedule="cosine", feedback=fb, verbose=False)
        va = evaluate(m, data["val"], batch, seq, device)
        te = evaluate(m, data["test"], batch, seq, device)
        log_step(f"fb{fb}_w256", "feedback_scaling",
                 {"width": 256, "inner": 2, "feedback": fb, "params": m.params(),
                  "mac_per_token_approx": approx_mac_steplm(256, 2),
                  "val_bpc": bpc(va), "test_bpc": bpc(te),
                  "wall_seconds": time.time() - t0, "device": str(device)})

    # 3) width scaling at fixed budget
    for w in (128, 256, 512):
        t0 = time.time()
        print(f"--- width={w} start ---", flush=True)
        m = train_hp(data, steps, device, w, 2, lr, lr_min, batch, seq, seed,
                     schedule="cosine", verbose=False)
        va = evaluate(m, data["val"], batch, seq, device)
        te = evaluate(m, data["test"], batch, seq, device)
        log_step(f"width{w}_inner2", "width_scaling",
                 {"width": w, "inner": 2, "feedback": 1.0, "params": m.params(),
                  "mac_per_token_approx": approx_mac_steplm(w, 2),
                  "val_bpc": bpc(va), "test_bpc": bpc(te),
                  "wall_seconds": time.time() - t0, "device": str(device)})

    # 4) NNT state decomposition at matched total dimension D=512
    for n, d in ((1, 512), (2, 256), (4, 128), (8, 64)):
        t0 = time.time()
        print(f"--- nnt N={n} d={d} start ---", flush=True)
        m = train_nnt(data, steps, device, n, d, 2, 1, "full", lr, lr_min, batch, seq, seed,
                      schedule="cosine")
        va = evaluate(m, data["val"], batch, seq, device)
        te = evaluate(m, data["test"], batch, seq, device)
        log_step(f"nnt_N{n}_d{d}_inner2", "nnt_decomposition",
                 {"n_cells": n, "d": d, "D": n * d, "inner": 2, "rank": 1,
                  "topology": "full", "params": m.params(),
                  "mac_per_token_approx": approx_mac_nnt(n, d, 2, 1),
                  "val_bpc": bpc(va), "test_bpc": bpc(te),
                  "wall_seconds": time.time() - t0, "device": str(device)})

    (RESULTS / "param_scaling_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"], "mac_approx": r["mac_per_token_approx"]}
                      for r in summary], indent=2))


if __name__ == "__main__":
    main()