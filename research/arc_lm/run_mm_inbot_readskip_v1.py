"""Readout token-embedding shortcut sweep on e_in32 D266 (2k EMA0.99).

h_read = h + lambda * tok_embedding only for the head (state unchanged).
Adds zero params for fixed lambda, +1 scalar for learnable.
"""
from __future__ import annotations
import argparse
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
    ("skip0.25", dict(readout_tok_skip=0.25)),
    ("skip0.5", dict(readout_tok_skip=0.5)),
    ("skip1.0", dict(readout_tok_skip=1.0)),
    ("skip2.0", dict(readout_tok_skip=2.0)),
    ("learn0", dict(readout_tok_skip=0.0, readout_tok_skip_learnable=True)),
    ("learn1", dict(readout_tok_skip=1.0, readout_tok_skip_learnable=True)),
]
DEFAULTS = dict(D=266, e_in=32, n_mats=3, inner=3, steps=2000, seq=64, batch=16,
                lr=0.003, lr_min=0.0003, seed=0, norm="rms", feedback=1.0,
                activation="gelu", clip=1.0, ema_decay=0.99, weight_decay=0.0,
                readout_tok_skip=0.0, readout_tok_skip_learnable=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    configs = CONFIGS
    if args.only:
        wanted = set(args.only.split(","))
        configs = [c for c in CONFIGS if c[0] in wanted]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    for name, kw in configs:
        cfg = dict(DEFAULTS); cfg.update(kw)
        tag = f"mm_inbot_readskip_v1_{name}"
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
                                  readout_tok_skip=cfg["readout_tok_skip"],
                                  readout_tok_skip_learnable=cfg["readout_tok_skip_learnable"]).to(device)
            assert sum(p.numel() for p in m.parameters()) == m.params()
            assert m.params() <= 298368 and m.mac_per_token() <= 294912
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=500, weight_decay=cfg["weight_decay"],
                                 ema_decay=cfg["ema_decay"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            learned = None
            if cfg["readout_tok_skip_learnable"]:
                learned = float(m.readout_skip.detach().cpu())
            rec = {"study": "mm_inbot_readskip_v1", "name": name, "tag": tag, **cfg,
                   "learned_readout_skip": learned,
                   "trainer": "cuda_graph_v1", "params": m.params(),
                   "mac_per_token_approx": m.mac_per_token(),
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(m.mac_per_token() <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived architecture readout token-embedding shortcut sweep; NOT Original ARC; single seed; short-horizon comparison."}
        except Exception as exc:
            rec = {"study": "mm_inbot_readskip_v1", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} learned={rec.get('learned_readout_skip')} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
