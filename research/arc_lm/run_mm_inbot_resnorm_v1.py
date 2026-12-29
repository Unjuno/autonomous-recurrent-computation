"""Preactivation residual and norm-position sweep on e_in32 D266 (2k EMA0.99)."""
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
    ("preact0.25", dict(preact_residual=0.25, norm_pos="z")),
    ("preact0.5", dict(preact_residual=0.5, norm_pos="z")),
    ("preact1.0", dict(preact_residual=1.0, norm_pos="z")),
    ("norm_pre", dict(norm_pos="pre", preact_residual=0.0)),
    ("norm_pre_res0.5", dict(norm_pos="pre", preact_residual=0.5)),
    ("norm_pre_res1.0", dict(norm_pos="pre", preact_residual=1.0)),
]
DEFAULTS = dict(D=266, e_in=32, n_mats=3, inner=3, steps=2000, seq=64, batch=16,
                lr=0.003, lr_min=0.0003, seed=0, norm="rms", feedback=1.0,
                activation="gelu", clip=1.0, ema_decay=0.99, weight_decay=0.0,
                norm_pos="z", preact_residual=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    configs = CONFIGS
    if args.only:
        wanted = set(args.only.split(","))
        configs = [c for c in CONFIGS if c[0] in wanted]
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    for name, kw in configs:
        cfg = dict(DEFAULTS); cfg.update(kw)
        tag = f"mm_inbot_resnorm_v1_{name}"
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
                                  norm_pos=cfg["norm_pos"],
                                  preact_residual=cfg["preact_residual"]).to(device)
            assert sum(p.numel() for p in m.parameters()) == m.params()
            assert m.params() <= 298368 and m.mac_per_token() <= 294912
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=500, weight_decay=cfg["weight_decay"],
                                 ema_decay=cfg["ema_decay"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "mm_inbot_resnorm_v1", "name": name, "tag": tag, **cfg,
                   "trainer": "cuda_graph_v1", "params": m.params(),
                   "mac_per_token_approx": m.mac_per_token(),
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(m.mac_per_token() <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived architecture preactivation residual / norm-position sweep; NOT Original ARC; single seed; 2k-step short-horizon."}
        except Exception as exc:
            rec = {"study": "mm_inbot_resnorm_v1", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
