"""GPU inference latency for derived PS-ARC hybrid next128 checkpoint(s)."""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "research" / "arc_tinystories_next128_v1"))
from tinystories_data_next128 import codebook, get_data  # noqa: E402
from run_psarc_hybrid import HybridARC, configs  # noqa: E402

REPS = 50
WARMUP = 5
BATCHES = (1, 512)


def median_ms_gpu(fn):
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(REPS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts)), float(np.min(ts)), float(np.max(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="speed_bench_hybrid_next128.json")
    args = ap.parse_args()
    device = torch.device("cuda")
    blob = torch.load(args.checkpoint, map_location=device, weights_only=True)
    variant = blob["variant"]
    cfg = blob["cfg"]
    net = HybridARC(cfg, 0, device, init="orth", inject_scale=7.0).to(device)
    net.load_state_dict(blob["state_dict"])
    net.eval()
    data = get_data()
    codes = torch.tensor(codebook("simplex15"), dtype=torch.float32, device=device)
    rows = []
    for batch in BATCHES:
        ids = torch.tensor(data["test_eval"]["x_ids"][:batch].astype(np.int64),
                           dtype=torch.long, device=device)

        def e2e():
            with torch.no_grad():
                out = net(ids)
                if cfg["learn_head"]:
                    return out.argmax(dim=-1)
                d2 = ((out[:, None, :] - codes[None, :, :]) ** 2).sum(-1)
                return d2.argmin(dim=1)

        med, mn, mx = median_ms_gpu(e2e)
        rows.append({
            "model": variant, "seed": int(blob["seed"]), "batch": batch,
            "width": cfg["width"], "cycle": cfg["cycle"], "prep": cfg["prep"],
            "learn_embed": cfg["learn_embed"], "learn_head": cfg["learn_head"],
            "tied": cfg["tied"], "e2e_ms_median": med, "e2e_ms_min": mn,
            "e2e_ms_max": mx, "e2e_ms_per_window_median": med / batch,
            "decode_checksum": int(e2e().sum().item() % 16),
        })
        print(variant, blob["seed"], "B", batch, round(med, 3), flush=True)
    out = {
        "study": "sc_psarc_hybrid_next128_speed_v1",
        "protocol": "CUDA RTX3080 Laptop GPU FP32, same protocol as arc_tinystories_next128_v1/speed_bench_next128.py; deterministic test windows; median 50 synchronized reps after 5 warmups; e2e encode+forward+decode; batch1 and batch512.",
        "checkpoint": str(Path(args.checkpoint).name),
        "raw_weights": True,
        "rows": rows,
        "limits": "Raw (non-EMA) saved weights; single seed/GPU; GPU latency includes Python/launch overhead; compare to existing TF JSON on same reported GPU model.",
    }
    (HERE / args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
