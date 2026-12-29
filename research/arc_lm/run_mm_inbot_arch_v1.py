"""Architecture/EMA micro-sweep on input-bottleneck winner e_in32 D266 (2k).

Tests z_bias, post_bias, step_gamma, gaussian W init, EMA 0.995/0.98, clip2.
All configs target-compliant.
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

CONFIGS = [
    ("z_bias", dict(z_bias=True)),
    ("post_bias", dict(post_bias=True)),
    ("step_gamma", dict(step_gamma=True)),
    ("gauss_init", dict(w_init="gauss")),
    ("ema0.995", dict(ema_decay=0.995)),
    ("ema0.98", dict(ema_decay=0.98)),
    ("clip2", dict(clip=2.0)),
]
DEFAULTS = dict(D=266, e_in=32, n_mats=3, inner=3, steps=2000, seq=64, batch=16,
                lr=0.003, lr_min=0.0003, seed=0, norm="rms", feedback=1.0,
                activation="gelu", clip=1.0, ema_decay=0.99, weight_decay=0.0,
                z_bias=False, post_bias=False, step_gamma=False, w_init="orth")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    for name, kw in CONFIGS:
        cfg = dict(DEFAULTS); cfg.update(kw)
        tag = f"mm_inbot_arch_v1_{name}"
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("val_bpc") is not None:
                continue
        t0 = time.time(); print(f"=== {name} start ===", flush=True)
        try:
            torch.manual_seed(cfg["seed"])
            m = MultiMatrixStepLM(data["vocab"], D=cfg["D"], n_mats=cfg["n_mats"],
                                  inner_steps=cfg["inner"], norm=cfg["norm"],
                                  seed=cfg["seed"], feedback=cfg["feedback"],
                                  activation=cfg["activation"], e_in=cfg["e_in"],
                                  z_bias=cfg["z_bias"], post_bias=cfg["post_bias"],
                                  step_gamma=cfg["step_gamma"], w_init=cfg["w_init"]).to(device)
            assert sum(p.numel() for p in m.parameters()) == m.params(), (sum(p.numel() for p in m.parameters()), m.params())
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=500, weight_decay=cfg["weight_decay"],
                                 ema_decay=cfg["ema_decay"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "mm_inbot_arch_v1", "name": name, "tag": tag, **cfg,
                   "trainer": "cuda_graph_v1", "params": m.params(),
                   "mac_per_token_approx": m.mac_per_token(),
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(m.mac_per_token() <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived architecture input-bottleneck micro-sweep; NOT Original ARC; single seed; short-horizon comparison."}
        except Exception as exc:
            rec = {"study": "mm_inbot_arch_v1", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
