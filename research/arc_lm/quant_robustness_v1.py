"""Low-precision robustness (bf16/fp16 full-model cast) evaluation on K2 10k and K3 60k."""
from __future__ import annotations
import json
from pathlib import Path
import torch
import torch.nn.functional as F

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from arc_lm_v1 import batched, bpc
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
K2_CKPT = Path(r"C:\Users\junny\AppData\Local\Temp\opencode\mm_k2_D315_10k.pt")
K3_CKPT = Path(r"C:\Users\junny\AppData\Local\Temp\opencode\mm_inbot_ckpt_e32_D266_60k.pt")


def eval_model(model, ids, device, batch=16, seq=64, batches=16, seed=1234):
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    tot, n = 0.0, 0
    with torch.no_grad():
        for _ in range(batches):
            x, y = batched(ids, batch, seq, rng, device)
            logits = model(x)
            tot += float(F.cross_entropy(logits.reshape(-1, 256).float(), y.reshape(-1), reduction="sum"))
            n += int(y.numel())
    return bpc(tot / n)


def load_model(kind, device):
    if kind == "K2_M2_D315_10k":
        ck = torch.load(K2_CKPT, map_location=device)
        m = MultiMatrixStepLM(256, D=315, n_mats=2, inner_steps=2, norm="rms",
                              seed=0, e_in=32).to(device)
        m.load_state_dict(ck["state_dict"])
    else:
        m = MultiMatrixStepLM(256, D=266, n_mats=3, inner_steps=3, norm="rms",
                              seed=0, e_in=32).to(device)
        m.load_state_dict(torch.load(K3_CKPT, map_location=device))
    m.eval()
    return m


def main():
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    res = {"study": "quant_robustness_v1", "eval_seq": 64, "batch": 16,
           "batches": 16, "seed": 1234, "models": {}}
    for kind in ("K2_M2_D315_10k", "K3_M3_D266_60k"):
        m32 = load_model(kind, device)
        p = m32.params()
        base = eval_model(m32, data["val"], device)
        entry = {"params": p, "fp32_val_bpc": base,
                 "fp32_weight_bytes": p * 4, "bf16_weight_bytes": p * 2,
                 "int8_weight_bytes": p}
        for dtype, name in ((torch.bfloat16, "bf16"), (torch.float16, "fp16")):
            try:
                mq = load_model(kind, device).to(dtype=dtype)
                v = eval_model(mq, data["val"], device)
                entry[f"{name}_val_bpc"] = v
                entry[f"{name}_delta_bpc"] = v - base
            except Exception as exc:
                entry[f"{name}_error"] = repr(exc)
        res["models"][kind] = entry
        print(kind, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in entry.items()}, flush=True)
    res["limits"] = "Full-model cast (weights+activations) evaluated on val windows, fp32 baseline; derived, NOT Original ARC."
    (RESULTS / "quant_robustness_v1.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
