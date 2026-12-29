"""2k sweep of hybrid fixed-window causal attention + recurrence (derived).

Compares dense K2 D310 baseline vs hybrid attention variants at D310/e_in32/
da16/window {8,16,32,64}, all budget-checked. Derived only; NOT Original ARC.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import torch

from hybrid_attn_step_lm_v1 import HybridAttnStepLM
from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from fast_graph_train_v1 import train_model_fast
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CONFIGS = [
    ("dense_D310", dict(kind="dense", D=310)),
    ("hybrid_w8", dict(kind="hybrid", D=310, window=8)),
    ("hybrid_w16", dict(kind="hybrid", D=310, window=16)),
    ("hybrid_w32", dict(kind="hybrid", D=310, window=32)),
    ("hybrid_w64", dict(kind="hybrid", D=310, window=64)),
]
DEFAULTS = dict(n_mats=2, inner=2, e_in=32, attn_da=16, feedback=1.0,
                steps=2000, seq=64, batch=16, lr=0.003, lr_min=0.0003,
                seed=0, ema_decay=0.99, weight_decay=0.0, clip=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    cfgs = CONFIGS
    if args.only:
        wanted = set(args.only.split(","))
        cfgs = [c for c in CONFIGS if c[0] in wanted]
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    for name, kw in cfgs:
        cfg = dict(DEFAULTS); cfg.update(kw)
        tag = f"hybrid_attn_v1_{name}"
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("val_bpc") is not None:
                continue
        t0 = time.time(); print(f"=== {name} start ===", flush=True)
        try:
            torch.manual_seed(cfg["seed"])
            if cfg["kind"] == "dense":
                m = MultiMatrixStepLM(data["vocab"], D=cfg["D"], n_mats=cfg["n_mats"],
                                      inner_steps=cfg["inner"], norm="rms",
                                      seed=cfg["seed"], feedback=cfg["feedback"],
                                      activation="gelu", e_in=cfg["e_in"]).to(device)
            else:
                m = HybridAttnStepLM(data["vocab"], D=cfg["D"], n_mats=cfg["n_mats"],
                                     inner_steps=cfg["inner"], e_in=cfg["e_in"],
                                     attn_da=cfg["attn_da"], window=cfg["window"],
                                     feedback=cfg["feedback"], seed=cfg["seed"]).to(device)
            actual = sum(p.numel() for p in m.parameters())
            assert actual == m.params(), (actual, m.params())
            assert m.params() <= 298368 and m.mac_per_token() <= 294912, (m.params(), m.mac_per_token())
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=500, weight_decay=cfg["weight_decay"],
                                 ema_decay=cfg["ema_decay"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "hybrid_attn_v1", "name": name, "tag": tag, **cfg,
                   "trainer": "cuda_graph_v1", "params": m.params(),
                   "mac_per_token_approx": m.mac_per_token(),
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(m.mac_per_token() <= 294912),
                   "state_floats": cfg["D"],
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived hybrid fixed-window attention + dense multi-matrix recurrence; NOT Original ARC; single seed; 2k steps."}
        except Exception as exc:
            rec = {"study": "hybrid_attn_v1", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} params={rec['params']} mac={rec['mac_per_token_approx']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
