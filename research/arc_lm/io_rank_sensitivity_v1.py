"""Cheap simulation: I/O bottleneck rank sensitivity on a trained dense checkpoint.

Post-hoc SVD truncation of embedding matrix E (256 x D) or head weight H (256 x D)
measures how much the trained model depends on full-rank I/O. Informs how large a
bottleneck e must be for dense state width ~D under the target parameter budget.
No training. Derived-architecture analysis only.
"""
from __future__ import annotations
import json
from pathlib import Path
import torch
import torch.nn.functional as F

from arc_step_lm_v1 import ARCStepLM
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_cosine_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def eval_bpc(model, data, dev, batch=16, seq=64, batches=16):
    model.eval()
    with torch.no_grad():
        return bpc(evaluate(model, data["val"], batch, seq, dev, batches=batches))


def trunc(M, k):
    U, S, Vh = torch.linalg.svd(M.float(), full_matrices=False)
    return (U[:, :k] * S[:k]) @ Vh[:k, :]


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    ckpt_name = "stepLM_bytes_cos_20m_w512_in2_40k_lr0005_s0.pt"
    ckpt = torch.load(HERE / "checkpoints" / ckpt_name, map_location="cpu")
    width = ckpt["W"].shape[0]
    model = ARCStepLM(256, width=width, inner_steps=2, seed=0).to(dev)
    model.load_state_dict(ckpt)
    E = ckpt["emb.weight"].clone()
    H = ckpt["head.weight"].clone()
    b = ckpt["head.bias"].clone()
    rec = {"study": "io_rank_sensitivity_v1", "checkpoint": ckpt_name, "width": width,
           "eval_batches": 16, "head_rank": {}, "emb_rank": {}, "both_rank": {},
           "emb_sv": [float(x) for x in torch.linalg.svdvals(E.float())[:16]],
           "head_sv": [float(x) for x in torch.linalg.svdvals(H.float())[:16]],
           "limits": "Post-hoc SVD truncation on trained checkpoint; diagnostic only."}
    base = eval_bpc(model, data, dev)
    rec["baseline_bpc"] = base
    ranks = [8, 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256]
    for k in ranks:
        with torch.no_grad():
            model.head.weight.copy_(trunc(H, k).to(dev))
        rec["head_rank"][str(k)] = eval_bpc(model, data, dev)
        with torch.no_grad():
            model.head.weight.copy_(H.to(dev))
            model.emb.weight.copy_(trunc(E, k).to(dev))
        rec["emb_rank"][str(k)] = eval_bpc(model, data, dev)
        with torch.no_grad():
            model.emb.weight.copy_(trunc(E, k).to(dev))
            model.head.weight.copy_(trunc(H, k).to(dev))
        rec["both_rank"][str(k)] = eval_bpc(model, data, dev)
        with torch.no_grad():
            model.emb.weight.copy_(E.to(dev))
            model.head.weight.copy_(H.to(dev))
        print(f"rank {k}: head={rec['head_rank'][str(k)]:.4f} "
              f"emb={rec['emb_rank'][str(k)]:.4f} both={rec['both_rank'][str(k)]:.4f}", flush=True)
    print("baseline", base)
    (RESULTS / "io_rank_sensitivity_v1.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
