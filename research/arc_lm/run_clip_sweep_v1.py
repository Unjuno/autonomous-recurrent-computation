"""Gradient-clip sweep (follow-up from HP sweep: noclip was +0.09 bpc worse)."""
from __future__ import annotations
import json
import math
import time
from pathlib import Path
import torch

from arc_step_lm_bytes_hp_v1 import train_hp
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CLIPS = [0.25, 0.5, 1.0, 2.0, 5.0, 0.0]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    steps, seq, batch, lr, lr_min, seed = 2000, 64, 16, 0.0005, 0.00005, 0
    summary = []
    for clip in CLIPS:
        name = "noclip" if clip == 0.0 else f"clip{clip}"
        tag = f"clip_sweep_v1_{name}"
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            m = train_hp(data, steps, device, 256, 2, lr, lr_min, batch, seq, seed,
                         schedule="cosine", clip=clip, verbose=False)
            va = evaluate(m, data["val"], batch, seq, device)
            te = evaluate(m, data["test"], batch, seq, device)
            rec = {"study": "clip_sweep_v1", "name": name, "tag": tag, "width": 256,
                   "inner": 2, "steps": steps, "seq": seq, "batch": batch, "lr": lr,
                   "lr_min": lr_min, "clip": clip, "seed": seed, "params": m.params(),
                   "val_bpc": bpc(va), "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device)}
        except Exception as exc:
            rec = {"study": "clip_sweep_v1", "name": name, "tag": tag, "width": 256,
                   "clip": clip, "val_bpc": None, "test_bpc": None,
                   "wall_seconds": time.time() - t0, "error": repr(exc)}
        summary.append(rec)
        (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} wall={rec['wall_seconds']:.0f}s ===", flush=True)
    ok = [r for r in summary if isinstance(r.get("val_bpc"), (int, float)) and not math.isnan(r["val_bpc"])]
    ok.sort(key=lambda r: r["val_bpc"])
    (RESULTS / "clip_sweep_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"]} for r in ok], indent=2))


if __name__ == "__main__":
    main()