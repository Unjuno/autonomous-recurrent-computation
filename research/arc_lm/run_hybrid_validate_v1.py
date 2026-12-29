"""Validation of the hybrid fixed-window attention model that beat K2 at 2k seed0.

hybrid_w32: D=310, e_in=32, M=2, I=2, da=16, window=32, params 296,734, MAC 288,752.
Runs seeds 1/2 at 2k and a 10k seed0 run (saves checkpoint for context tests).
Derived only; NOT Original ARC.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import torch

from hybrid_attn_step_lm_v1 import HybridAttnStepLM
from fast_graph_train_v1 import train_model_fast
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CKPT = Path(r"C:\Users\junny\AppData\Local\Temp\opencode\mm_hybrid_w32_D310_10k.pt")

CONFIGS = [
    ("w32_s1_2k", dict(seed=1, steps=2000)),
    ("w32_s2_2k", dict(seed=2, steps=2000)),
    ("w32_s0_10k", dict(seed=0, steps=10000)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    cfgs = CONFIGS
    if args.only:
        wanted = set(args.only.split(","))
        cfgs = [c for c in cfgs if c[0] in wanted]
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    for name, kw in cfgs:
        tag = f"hybrid_attn_v1_{name}"
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("val_bpc") is not None:
                continue
        t0 = time.time(); print(f"=== {name} start ===", flush=True)
        try:
            torch.manual_seed(kw["seed"])
            m = HybridAttnStepLM(256, D=310, n_mats=2, inner_steps=2, e_in=32,
                                 attn_da=16, window=32, seed=kw["seed"]).to(device)
            actual = sum(p.numel() for p in m.parameters())
            assert actual == m.params() and m.params() <= 298368 and m.mac_per_token() <= 294912
            m = train_model_fast(m, data, kw["steps"], device, lr=0.003, lr_min=0.0003,
                                 batch=16, seq=64, seed=kw["seed"], clip=1.0, verbose=True,
                                 log_every=max(500, kw["steps"] // 5), weight_decay=0.0,
                                 ema_decay=0.99)
            va = evaluate(m, data["val"], 16, 64, device)
            te = evaluate(m, data["test"], 16, 64, device)
            if kw["steps"] == 10000:
                torch.save({"state_dict": m.state_dict(), "D": 310, "n_mats": 2,
                            "inner": 2, "e_in": 32, "attn_da": 16, "window": 32,
                            "seed": kw["seed"], "steps": kw["steps"]}, CKPT)
            rec = {"study": "hybrid_attn_v1", "name": name, "tag": tag,
                   "kind": "hybrid", "D": 310, "n_mats": 2, "inner": 2, "e_in": 32,
                   "attn_da": 16, "window": 32, "feedback": 1.0, "steps": kw["steps"],
                   "seq": 64, "batch": 16, "lr": 0.003, "lr_min": 0.0003,
                   "seed": kw["seed"], "ema_decay": 0.99, "weight_decay": 0.0, "clip": 1.0,
                   "trainer": "cuda_graph_v1", "params": m.params(),
                   "mac_per_token_approx": m.mac_per_token(),
                   "within_target_params": True, "within_target_mac": True,
                   "state_floats": 310,
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived hybrid fixed-window attention + dense multi-matrix recurrence; NOT Original ARC; single seed per row."}
        except Exception as exc:
            rec = {"study": "hybrid_attn_v1", "name": name, "tag": tag,
                   **kw, "params": None, "val_bpc": None, "test_bpc": None,
                   "wall_seconds": time.time() - t0, "device": str(device), "error": repr(exc)}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
