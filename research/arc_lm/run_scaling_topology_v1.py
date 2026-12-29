"""Compute-budget scaling across recurrence topologies K1..K4 (M=I=K).

For each budget scale s, D is scaled from the balanced 0.1x-budget frontier
base D {K1:412, K2:315, K3:266, K4:235} * s, so that at each scale the four
topologies have nearly equal params and MAC/token. 2k steps, batch16 seq64,
Adam cosine lr3e-3->3e-4, EMA0.99, e_in=32, seed0.
s=1.0 anchors already exist in mm_frontier_v1_K* files and are not rerun.
s>1 is an over-target-budget scaling diagnostic; derived only, NOT Original ARC.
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
BASE_D = {1: 412, 2: 315, 3: 266, 4: 235}
SCALES = [0.5, 0.75, 1.5]
DEFAULTS = dict(e_in=32, norm="rms", feedback=1.0, activation="gelu",
                steps=2000, seq=64, batch=16, lr=0.003, lr_min=0.0003,
                seed=0, ema_decay=0.99, weight_decay=0.0, clip=1.0)


def configs():
    out = []
    for s in SCALES:
        for K in (1, 2, 3, 4):
            D = round(BASE_D[K] * s)
            out.append((f"s{s}_K{K}_D{D}", s, K, D))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    cfgs = configs()
    if args.only:
        wanted = set(args.only.split(","))
        cfgs = [c for c in cfgs if c[0] in wanted]
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    for name, s, K, D in cfgs:
        cfg = dict(DEFAULTS); cfg.update(dict(D=D, n_mats=K, inner=K))
        tag = f"scaling_topology_v1_{name}"
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("val_bpc") is not None:
                continue
        t0 = time.time(); print(f"=== {name} start ===", flush=True)
        try:
            torch.manual_seed(cfg["seed"])
            m = MultiMatrixStepLM(data["vocab"], D=D, n_mats=K, inner_steps=K,
                                  norm=cfg["norm"], seed=cfg["seed"],
                                  feedback=cfg["feedback"], activation=cfg["activation"],
                                  e_in=cfg["e_in"]).to(device)
            actual = sum(p.numel() for p in m.parameters())
            assert actual == m.params(), (actual, m.params())
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=500, weight_decay=cfg["weight_decay"],
                                 ema_decay=cfg["ema_decay"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "scaling_topology_v1", "name": name, "tag": tag,
                   "scale": s, "K": K, **cfg, "trainer": "cuda_graph_v1",
                   "params": m.params(), "mac_per_token_approx": m.mac_per_token(),
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(m.mac_per_token() <= 294912),
                   "state_floats": D,
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived topology x budget scaling diagnostic (M=I=K, D=s*baseD); NOT Original ARC; single seed; 2k steps; s>1 over target budget."}
        except Exception as exc:
            rec = {"study": "scaling_topology_v1", "name": name, "tag": tag,
                   "scale": s, "K": K, **cfg, "params": None, "mac_per_token_approx": None,
                   "val_bpc": None, "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} params={rec['params']} mac={rec['mac_per_token_approx']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
