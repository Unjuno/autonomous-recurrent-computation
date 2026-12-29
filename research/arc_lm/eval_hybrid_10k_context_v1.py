"""Context-length eval for the hybrid_w32 10k checkpoint (trained seq64)."""
from __future__ import annotations
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F

from hybrid_attn_step_lm_v1 import HybridAttnStepLM
from arc_lm_v1 import bpc, batched
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CKPT = Path(r"C:\Users\junny\AppData\Local\Temp\opencode\mm_hybrid_w32_D310_10k.pt")


def eval_bpc(model, ids, batch, seq, device, batches=16, seed=1234):
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    tot, n = 0.0, 0
    with torch.no_grad():
        for _ in range(batches):
            x, y = batched(ids, batch, seq, rng, device)
            logits = model(x)
            tot += float(F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="sum"))
            n += int(y.numel())
    return bpc(tot / n)


def main():
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    ck = torch.load(CKPT, map_location=device)
    m = HybridAttnStepLM(256, D=310, n_mats=2, inner_steps=2, e_in=32,
                         attn_da=16, window=32, seed=ck["seed"]).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    res = {"study": "eval_hybrid_10k_context_v1", "train_steps": int(ck["steps"]),
           "params": m.params(), "mac_per_token": m.mac_per_token(),
           "state_floats": 310, "attn_window": 32, "eval_batch": 16,
           "eval_batches": 16, "eval_seed": 1234, "results": {}}
    for seq in (64, 128, 256, 512, 1024):
        va = eval_bpc(m, data["val"], 16, seq, device)
        te = eval_bpc(m, data["test"], 16, seq, device)
        res["results"][str(seq)] = {"val_bpc": va, "test_bpc": te}
        print(seq, round(va, 4), round(te, 4), flush=True)
    res["limits"] = ("Hybrid fixed-window attention (window32) + dense recurrence 10k checkpoint trained seq64; "
                     "same eval protocol as K2 10k context eval (batch16 batches16 seed1234); derived, NOT Original ARC.")
    (RESULTS / "eval_hybrid_10k_context_v1.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
