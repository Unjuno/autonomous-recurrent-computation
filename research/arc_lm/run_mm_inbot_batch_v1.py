"""Batch-size training-efficiency test for input-bottleneck e32 D266 (EMA0.99).

Compares batch32/20k and batch64/10k (both 40.96M tokens) against batch16/40k (2.1803/2.0484).
"""
from __future__ import annotations
import argparse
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
TMP = Path(r"C:\Users\junny\AppData\Local\Temp\opencode")

CONFIGS = [
    ("b32_20k", dict(batch=32, steps=20000)),
    ("b64_10k", dict(batch=64, steps=10000)),
    ("b32_10k", dict(batch=32, steps=10000)),
]
DEFAULTS = dict(D=266, e_in=32, n_mats=3, inner=3, seq=64, lr=0.003, lr_min=0.0003,
                seed=0, norm="rms", feedback=1.0, activation="gelu", clip=1.0,
                ema_decay=0.99, weight_decay=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    configs = CONFIGS
    if args.only:
        wanted = set(args.only.split(","))
        configs = [c for c in CONFIGS if c[0] in wanted]
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    for name, kw in configs:
        cfg = dict(DEFAULTS); cfg.update(kw)
        tag = f"mm_inbot_batch_v1_{name}"
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("val_bpc") is not None:
                continue
        t0 = time.time(); print(f"=== {name} start ===", flush=True)
        torch.manual_seed(0)
        m = MultiMatrixStepLM(data["vocab"], D=cfg["D"], n_mats=cfg["n_mats"],
                              inner_steps=cfg["inner"], norm=cfg["norm"], seed=0,
                              feedback=1.0, activation="gelu", e_in=cfg["e_in"]).to(device)
        assert sum(p.numel() for p in m.parameters()) == m.params()
        m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                             lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                             seed=0, clip=cfg["clip"], verbose=True, log_every=2000,
                             ema_decay=cfg["ema_decay"])
        ck = TMP / f"mm_inbot_batch_v1_{name}.pt"
        torch.save(m.state_dict(), ck)
        va = evaluate(m, data["val"], 16, 64, device)
        te = evaluate(m, data["test"], 16, 64, device)
        rec = {"study": "mm_inbot_batch_v1", "name": name, "tag": tag, **cfg,
               "trainer": "cuda_graph_v1", "params": m.params(),
               "mac_per_token_approx": m.mac_per_token(),
               "within_target_params": bool(m.params() <= 298368),
               "within_target_mac": bool(m.mac_per_token() <= 294912),
               "tokens_processed": cfg["steps"] * cfg["batch"] * cfg["seq"],
               "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
               "wall_seconds": time.time() - t0, "device": str(device), "error": None,
               "limits": "Derived architecture batch-size training-efficiency test; NOT Original ARC; single seed."}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']:.4f} test={rec['test_bpc']:.4f} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
