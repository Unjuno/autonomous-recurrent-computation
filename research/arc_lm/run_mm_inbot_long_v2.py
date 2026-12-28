"""40k-step EMA run for input-bottleneck best e_in=32, D=266 (derived).

seed0, lr3e-3->3e-4 cosine, EMA0.99, batch16 seq64 = 40.96M tokens (equal tokens
to TF bytes d384 20k batch32). params 297,590 (0.0997x), MAC 288,876 (0.0980x).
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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    cfg = dict(D=266, e_in=32, n_mats=3, inner=3, steps=40000, seq=64, batch=16,
               lr=0.003, lr_min=0.0003, seed=0, norm="rms", feedback=1.0,
               activation="gelu", clip=1.0, ema_decay=0.99, weight_decay=0.0)
    tag = "mm_inbot_long_v2_e32_D266_ema0.99_40k"
    out = RESULTS / f"{tag}.json"
    if out.exists():
        prev = json.loads(out.read_text(encoding="utf-8"))
        if prev.get("val_bpc") is not None:
            print("exists, skip", flush=True)
            return
    t0 = time.time()
    print("=== 40k e32 D266 EMA start ===", flush=True)
    torch.manual_seed(cfg["seed"])
    m = MultiMatrixStepLM(data["vocab"], D=cfg["D"], n_mats=cfg["n_mats"],
                          inner_steps=cfg["inner"], norm=cfg["norm"],
                          seed=cfg["seed"], feedback=cfg["feedback"],
                          activation=cfg["activation"], e_in=cfg["e_in"]).to(device)
    assert sum(p.numel() for p in m.parameters()) == m.params()
    m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                         lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                         seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                         log_every=2000, weight_decay=cfg["weight_decay"],
                         ema_decay=cfg["ema_decay"])
    va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
    te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
    rec = {"study": "mm_inbot_long_v2", "name": "e32_D266_ema0.99_40k", "tag": tag,
           **cfg, "trainer": "cuda_graph_v1", "params": m.params(),
           "mac_per_token_approx": m.mac_per_token(),
           "within_target_params": bool(m.params() <= 298368),
           "within_target_mac": bool(m.mac_per_token() <= 294912),
           "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
           "wall_seconds": time.time() - t0, "device": str(device), "error": None,
           "limits": "Derived architecture 40k-step input-bottleneck EMA run; NOT Original ARC; single seed."}
    out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"=== 40k e32 D266 EMA done val={rec['val_bpc']} test={rec['test_bpc']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
