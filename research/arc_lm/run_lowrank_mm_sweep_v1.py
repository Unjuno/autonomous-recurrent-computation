"""2k-step sweep of low-rank dense-transition step-LM variants (derived)."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import torch

from lowrank_mm_step_lm_v1 import LowRankMMStepLM
from fast_graph_train_v1 import train_model_fast
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CONFIGS = [
    ("D384_r64_M3_in3", dict(D=384, r=64, n_mats=3, inner=3)),
    ("D384_r76_M3_in3", dict(D=384, r=76, n_mats=3, inner=3)),
    ("D384_r64_M2_in3", dict(D=384, r=64, n_mats=2, inner=3)),
    ("D432_r60_M3_in3", dict(D=432, r=60, n_mats=3, inner=3)),
    ("D448_r59_M3_in3", dict(D=448, r=59, n_mats=3, inner=3)),
    ("D512_r44_M3_in3", dict(D=512, r=44, n_mats=3, inner=3)),
    ("D360_r64_M2_in4", dict(D=360, r=64, n_mats=2, inner=4)),
    ("D320_r64_M4_in4", dict(D=320, r=64, n_mats=4, inner=4)),
]
DEFAULTS = dict(e_in=32, feedback=1.0, activation="gelu", steps=2000, seq=64,
                batch=16, lr=0.003, lr_min=0.0003, seed=0, ema_decay=0.99,
                weight_decay=0.0)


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
        tag = f"lowrank_mm_v1_{name}"
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("val_bpc") is not None:
                continue
        t0 = time.time(); print(f"=== {name} start ===", flush=True)
        try:
            torch.manual_seed(cfg["seed"])
            m = LowRankMMStepLM(256, D=cfg["D"], r=cfg["r"], n_mats=cfg["n_mats"],
                                inner_steps=cfg["inner"], e_in=cfg["e_in"],
                                feedback=cfg["feedback"], seed=cfg["seed"],
                                activation=cfg["activation"]).to(device)
            actual = sum(p.numel() for p in m.parameters())
            assert actual == m.params(), (actual, m.params())
            assert m.params() <= 298368 and m.mac_per_token() <= 294912, (m.params(), m.mac_per_token())
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=1.0, verbose=True,
                                 log_every=500, weight_decay=cfg["weight_decay"],
                                 ema_decay=cfg["ema_decay"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "lowrank_mm_v1", "name": name, "tag": tag, **cfg,
                   "trainer": "cuda_graph_v1", "params": m.params(),
                   "mac_per_token_approx": m.mac_per_token(),
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(m.mac_per_token() <= 294912),
                   "state_floats": cfg["D"],
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived low-rank dense-transition recurrent byte LM; NOT Original ARC; single seed; 2k-step short-horizon comparison."}
        except Exception as exc:
            rec = {"study": "lowrank_mm_v1", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} params={rec['params']} mac={rec['mac_per_token_approx']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
