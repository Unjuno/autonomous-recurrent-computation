"""10k-step continuation/long-horizon check for the new frontier best
K2_M2_D315 e_in=32 (2k 3-seed 2.4582/2.3563, beating K3_M3_D266 2.4768/2.3666).
Same recipe as mm_inbot long runs: batch16 seq64, cosine lr3e-3->3e-4, EMA0.99.
Derived only; NOT Original ARC.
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
CKPT = Path(r"C:\Users\junny\AppData\Local\Temp\opencode\mm_k2_D315_10k.pt")


def main():
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    steps, batch, seq = 10000, 16, 64
    torch.manual_seed(0)
    m = MultiMatrixStepLM(data["vocab"], D=315, n_mats=2, inner_steps=2,
                          norm="rms", seed=0, feedback=1.0, activation="gelu",
                          e_in=32).to(device)
    assert sum(p.numel() for p in m.parameters()) == m.params()
    assert m.params() <= 298368 and m.mac_per_token() <= 294912
    t0 = time.time()
    m = train_model_fast(m, data, steps, device, lr=0.003, lr_min=0.0003,
                         batch=batch, seq=seq, seed=0, clip=1.0, verbose=True,
                         log_every=1000, weight_decay=0.0, ema_decay=0.99)
    va = evaluate(m, data["val"], batch, seq, device)
    te = evaluate(m, data["test"], batch, seq, device)
    torch.save({"state_dict": m.state_dict(), "D": 315, "n_mats": 2, "inner": 2,
                "e_in": 32, "steps": steps}, CKPT)
    rec = {"study": "mm_k2_validate_v1", "name": "D315_M2_I2_e32_10k_s0",
           "tag": "mm_k2_validate_v1_D315_M2_I2_e32_10k_s0",
           "D": 315, "n_mats": 2, "inner": 2, "e_in": 32, "norm": "rms",
           "feedback": 1.0, "activation": "gelu", "steps": steps, "seq": seq,
           "batch": batch, "lr": 0.003, "lr_min": 0.0003, "seed": 0,
           "ema_decay": 0.99, "weight_decay": 0.0, "clip": 1.0,
           "trainer": "cuda_graph_v1", "params": m.params(),
           "mac_per_token_approx": m.mac_per_token(),
           "within_target_params": True, "within_target_mac": True,
           "state_floats": 315, "val_ce": va, "val_bpc": bpc(va),
           "test_ce": te, "test_bpc": bpc(te), "wall_seconds": time.time() - t0,
           "device": str(device), "error": None,
           "limits": "Derived dense multi-matrix long-horizon validation; NOT Original ARC; single seed; 10k steps."}
    out = RESULTS / "mm_k2_validate_v1_D315_M2_I2_e32_10k_s0.json"
    out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("val_bpc", "test_bpc", "params",
                                          "mac_per_token_approx", "wall_seconds")},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
