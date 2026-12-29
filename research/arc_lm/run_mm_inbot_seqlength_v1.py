"""Train input-bottleneck model with seq=128 (5000 steps batch16 = 10.24M tokens)
and compare against seq=64 (10000 steps batch16 = 10.24M tokens) at eval contexts
64/128/256 with identical evaluation sampling (evaluate batch16 batches16 seed1234).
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
TMP = Path(r"C:\Users\junny\AppData\Local\Temp\opencode")
CKPT64 = TMP / "mm_inbot_ckpt_e32_D266_10k.pt"
CKPT128 = TMP / "mm_inbot_ckpt_e32_D266_seq128_5k.pt"


def make_model(device):
    return MultiMatrixStepLM(256, D=266, n_mats=3, inner_steps=3, norm="rms",
                             seed=0, e_in=32).to(device)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    train_wall = None
    if not CKPT128.exists():
        torch.manual_seed(0)
        m = make_model(device)
        t0 = time.time()
        m = train_model_fast(m, data, 5000, device, lr=0.003, lr_min=0.0003,
                             batch=16, seq=128, seed=0, clip=1.0, verbose=True,
                             log_every=1000, ema_decay=0.99)
        TMP.mkdir(parents=True, exist_ok=True)
        torch.save(m.state_dict(), CKPT128)
        train_wall = time.time() - t0
        print(f"saved {CKPT128} ({CKPT128.stat().st_size} bytes) wall={train_wall:.0f}s", flush=True)
    models = {}
    for name, path in (("seq64_10k", CKPT64), ("seq128_5k", CKPT128)):
        m = make_model(device)
        m.load_state_dict(torch.load(path, map_location=device))
        m.eval()
        models[name] = m
    res = {"study": "mm_inbot_seqlength_v1",
           "params": models["seq64_10k"].params(),
           "mac_per_token": models["seq128_5k"].mac_per_token(),
           "train_tokens": 10_240_000,
           "seq128_train_wall_seconds": train_wall,
           "eval_batch": 16, "eval_batches": 16, "eval_seed": 1234,
           "results": {}}
    for name, m in models.items():
        res["results"][name] = {}
        for seq in (64, 128, 256):
            t0 = time.time()
            va = evaluate(m, data["val"], 16, seq, device, batches=16, seed=1234)
            te = evaluate(m, data["test"], 16, seq, device, batches=16, seed=1234)
            res["results"][name][str(seq)] = {
                "val_bpc": bpc(va), "test_bpc": bpc(te),
                "val_ce": va, "test_ce": te, "wall_seconds": time.time() - t0}
            print(name, seq, round(bpc(va), 4), round(bpc(te), 4),
                  f"({time.time()-t0:.1f}s)", flush=True)
    res["limits"] = ("Same 10.24M training tokens; seq64 run uses 10k steps x batch16, seq128 run "
                     "uses 5k steps x batch16 (half optimizer steps, double seq) with identical LR "
                     "schedule shape; single seed; eval uses identical fixed sampling.")
    (RESULTS / "mm_inbot_seqlength_v1.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
