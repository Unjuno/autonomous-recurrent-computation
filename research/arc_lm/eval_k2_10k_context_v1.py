"""Full held-out context-length evaluation of the K2_M2_D315 10k checkpoint.

Trained at seq64; evaluated unchanged at seq=64..1024 with the same protocol
as eval_60k_context_full_v1 (batch16, batches16, seed1234), plus per-64-token
chunk bpc at seq1024 to show where context gains accrue. Derived only; NOT ARC.
"""
from __future__ import annotations
import json
import math
import time
from pathlib import Path
import torch
import torch.nn.functional as F

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from arc_lm_v1 import bpc, batched
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CKPT = Path(r"C:\Users\junny\AppData\Local\Temp\opencode\mm_k2_D315_10k.pt")


def eval_with_chunks(model, ids, batch, seq, device, batches=16, seed=1234):
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    total, n = 0.0, 0
    nch = seq // 64
    csum = [0.0] * nch
    cn = [0] * nch
    with torch.no_grad():
        for _ in range(batches):
            x, y = batched(ids, batch, seq, rng, device)
            logits = model(x)
            ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="none").view(batch, seq)
            total += float(ce.sum())
            n += y.numel()
            for c in range(nch):
                part = ce[:, c * 64:(c + 1) * 64]
                csum[c] += float(part.sum())
                cn[c] += int(part.numel())
    chunks_bpc = [csum[c] / cn[c] / math.log(2.0) for c in range(nch)]
    return total / n, chunks_bpc


def main():
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    ck = torch.load(CKPT, map_location=device)
    torch.manual_seed(0)
    m = MultiMatrixStepLM(256, D=315, n_mats=2, inner_steps=2, norm="rms",
                          seed=0, e_in=32).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    res = {"study": "eval_k2_10k_context_v1", "train_steps": int(ck["steps"]),
           "params": m.params(), "mac_per_token": m.mac_per_token(),
           "state_floats": 315, "eval_batch": 16, "eval_batches": 16,
           "eval_seed": 1234, "results": {}}
    for seq in (64, 128, 256, 512, 1024):
        t0 = time.time()
        va, chunks_v = eval_with_chunks(m, data["val"], 16, seq, device, 16, 1234)
        te, chunks_t = eval_with_chunks(m, data["test"], 16, seq, device, 16, 1234)
        rec = {"val_bpc": bpc(va), "test_bpc": bpc(te),
               "wall_seconds": time.time() - t0}
        if seq == 1024:
            rec["val_chunks64_bpc"] = chunks_v
            rec["test_chunks64_bpc"] = chunks_t
        res["results"][str(seq)] = rec
        print(seq, round(bpc(va), 4), round(bpc(te), 4), f"{time.time()-t0:.1f}s", flush=True)
        if seq == 1024:
            print("val chunks64", [round(v, 4) for v in chunks_v], flush=True)
    res["limits"] = ("K2_M2_D315 10k EMA0.99 checkpoint trained seq64, evaluated unchanged on held-out "
                     "windows of length seq; same batch/batches/seed across lengths; single seed; derived, NOT Original ARC.")
    (RESULTS / "eval_k2_10k_context_v1.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
