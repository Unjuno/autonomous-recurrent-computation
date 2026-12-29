"""Matched-window context extrapolation check for the K2_M2_D315 10k checkpoint at
eval seq=512 and 1024 (trained seq=64): continuous state vs reset every 64 tokens.
Same protocol as context_extrapolation_60k_fair_v1. Derived only; NOT ARC.
"""
from __future__ import annotations
import json
from pathlib import Path
import torch
import torch.nn.functional as F

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from arc_lm_v1 import bpc
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CKPT = Path(r"C:\Users\junny\AppData\Local\Temp\opencode\mm_k2_D315_10k.pt")


def eval_windows(model, ids, seq, batches, batch, device):
    rng = torch.Generator().manual_seed(2026)
    starts = torch.randint(len(ids) - seq - 1, (batches, batch), generator=rng)
    cont_sum = 0.0
    reset_sum = 0.0
    n_tok = 0
    first_diff = 0.0
    with torch.no_grad():
        for b in range(batches):
            x = torch.stack([ids[int(s):int(s) + seq] for s in starts[b]]).to(device)
            y = torch.stack([ids[int(s) + 1:int(s) + 1 + seq] for s in starts[b]]).to(device)
            lc = model(x)
            parts = [model(x[:, c * 64:(c + 1) * 64]) for c in range(seq // 64)]
            lr = torch.cat(parts, dim=1)
            first_diff = max(first_diff, float((lc[:, :64] - lr[:, :64]).abs().max()))
            ytail = y[:, 64:].reshape(-1)
            cont_sum += float(F.cross_entropy(lc[:, 64:].reshape(-1, 256), ytail, reduction="sum"))
            reset_sum += float(F.cross_entropy(lr[:, 64:].reshape(-1, 256), ytail, reduction="sum"))
            n_tok += int(ytail.numel())
    return {"tail_tokens": n_tok,
            "continuous_val_bpc": bpc(cont_sum / n_tok),
            "reset64_val_bpc": bpc(reset_sum / n_tok),
            "delta_continuous_minus_reset64_bpc": bpc(cont_sum / n_tok) - bpc(reset_sum / n_tok),
            "first64_max_abs_logit_diff": first_diff}


def main():
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    ck = torch.load(CKPT, map_location=device)
    torch.manual_seed(0)
    model = MultiMatrixStepLM(256, D=315, n_mats=2, inner_steps=2, norm="rms",
                              seed=0, e_in=32).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    res = {"study": "context_extrapolation_k2_10k_fair_v1", "trained_seq": 64,
           "train_steps": int(ck["steps"]), "params": model.params(),
           "mac_per_token": model.mac_per_token(), "state_floats": 315,
           "batch": 16, "batches": 8, "windows": {}}
    for seq in (512, 1024):
        res["windows"][str(seq)] = {}
        for split in ("val", "test"):
            r = eval_windows(model, data[split], seq, 8, 16, device)
            res["windows"][str(seq)][split] = r
            print(seq, split, r, flush=True)
    res["limits"] = ("K2_M2_D315 10k EMA0.99 checkpoint trained/evaluated seq64; matched windows; continuous "
                     "state vs reset every 64 tokens; positions 0..63 logits identical; single seed; derived, NOT Original ARC.")
    (RESULTS / "context_extrapolation_k2_10k_fair_v1.json").write_text(
        json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
