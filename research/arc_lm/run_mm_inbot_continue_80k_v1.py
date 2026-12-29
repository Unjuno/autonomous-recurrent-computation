"""Continue the 60k EMA checkpoint for 20k more steps (total 80k, warm-restart
cosine lr1e-3 -> 1e-4, batch16 seq64, EMA0.99) and evaluate at seq64.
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
CKPT60 = TMP / "mm_inbot_ckpt_e32_D266_60k.pt"
CKPT80 = TMP / "mm_inbot_ckpt_e32_D266_80k.pt"


def main():
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    torch.manual_seed(0)
    m = MultiMatrixStepLM(256, D=266, n_mats=3, inner_steps=3, norm="rms",
                          seed=0, e_in=32).to(device)
    m.load_state_dict(torch.load(CKPT60, map_location=device))
    t0 = time.time()
    print("=== 80k continuation start ===", flush=True)
    m = train_model_fast(m, data, 20000, device, lr=0.001, lr_min=0.0001,
                         batch=16, seq=64, seed=0, clip=1.0, verbose=True,
                         log_every=2000, ema_decay=0.99)
    torch.save(m.state_dict(), CKPT80)
    va = evaluate(m, data["val"], 16, 64, device)
    te = evaluate(m, data["test"], 16, 64, device)
    rec = {"study": "mm_inbot_continue_80k_v1",
           "name": "e32_D266_ema0.99_60k_plus_20k_warmrestart_lr1e-3",
           "total_steps": 80000, "additional_steps": 20000,
           "continuation_lr": 0.001, "continuation_lr_min": 0.0001,
           "params": m.params(), "mac_per_token_approx": m.mac_per_token(),
           "within_target_params": bool(m.params() <= 298368),
           "within_target_mac": bool(m.mac_per_token() <= 294912),
           "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
           "wall_seconds": time.time() - t0, "device": str(device),
           "limits": "Derived architecture; continuation from 60k EMA checkpoint with warm-restart cosine lr1e-3->1e-4 for 20k steps; NOT Original ARC; single seed."}
    (RESULTS / "mm_inbot_continue_80k_v1.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"=== 80k done val={rec['val_bpc']:.4f} test={rec['test_bpc']:.4f} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
