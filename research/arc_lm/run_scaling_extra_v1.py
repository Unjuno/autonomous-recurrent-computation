"""Additional scaling checks: lr at D640, D640 long run, multi-seed endpoints,
and extra inner depth at fixed params (over-MAC diagnostic).

Derived architecture only; NOT Original ARC; seed0 unless specified.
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
    ("D640_lr1e-3", dict(D=640, lr=0.001, lr_min=0.0001, steps=2000, seed=0)),
    ("D640_lr1p5e-3", dict(D=640, lr=0.0015, lr_min=0.00015, steps=2000, seed=0)),
    ("D640_lr2e-3", dict(D=640, lr=0.002, lr_min=0.0002, steps=2000, seed=0)),
    ("D640_5k_lr3e-3", dict(D=640, lr=0.003, lr_min=0.0003, steps=5000, seed=0)),
    ("D640_s1", dict(D=640, lr=0.003, lr_min=0.0003, steps=2000, seed=1)),
    ("D640_s2", dict(D=640, lr=0.003, lr_min=0.0003, steps=2000, seed=2)),
    ("D128_s1", dict(D=128, lr=0.003, lr_min=0.0003, steps=2000, seed=1)),
    ("D128_s2", dict(D=128, lr=0.003, lr_min=0.0003, steps=2000, seed=2)),
    ("K2_I3_D315", dict(D=315, inner=3, lr=0.003, lr_min=0.0003, steps=2000, seed=0)),
]
DEFAULTS = dict(n_mats=2, inner=2, e_in=32, feedback=1.0, activation="gelu",
                norm="rms", seq=64, batch=16, ema_decay=0.99, weight_decay=0.0,
                clip=1.0)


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
        tag = f"scaling_extra_v1_{name}"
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
                                  activation=cfg["activation"], e_in=cfg["e_in"]).to(device)
            actual = sum(p.numel() for p in m.parameters())
            assert actual == m.params(), (actual, m.params())
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=max(1000, cfg["steps"] // 4),
                                 weight_decay=cfg["weight_decay"],
                                 ema_decay=cfg["ema_decay"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "scaling_extra_v1", "name": name, "tag": tag, **cfg,
                   "trainer": "cuda_graph_v1", "params": m.params(),
                   "mac_per_token_approx": m.mac_per_token(),
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(m.mac_per_token() <= 294912),
                   "state_floats": cfg["D"],
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived additional scaling check (lr / longer steps / seeds / extra inner depth); NOT Original ARC; single seed per row; over-budget diagnostics labeled."}
        except Exception as exc:
            rec = {"study": "scaling_extra_v1", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} params={rec['params']} mac={rec['mac_per_token_approx']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
