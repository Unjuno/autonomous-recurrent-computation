"""Width / state-size scaling of the derived dense multi-matrix recurrence.

Fixed topology K2_M2_I2 (2 independent dense W, 2 inner steps, e_in=32,
RMSNorm preact, GELU, 1-bit feedback, untied head), seed0, 2k steps,
batch16 seq64, Adam cosine lr3e-3->3e-4, EMA0.99, CUDA-graph trainer.
Sweeps D beyond the 0.1x target budget up to D=640 as a scaling diagnostic
(over-budget points are clearly labeled; NOT frontier claims; NOT Original ARC).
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
D_LIST = [64, 128, 192, 256, 384, 480, 640]
DEFAULTS = dict(n_mats=2, inner=2, e_in=32, norm="rms", feedback=1.0,
                activation="gelu", steps=2000, seq=64, batch=16, lr=0.003,
                lr_min=0.0003, seed=0, ema_decay=0.99, weight_decay=0.0, clip=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    ds = D_LIST
    if args.only:
        wanted = {int(x) for x in args.only.split(",")}
        ds = [d for d in D_LIST if d in wanted]
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    for D in ds:
        cfg = dict(DEFAULTS); cfg["D"] = D
        tag = f"scaling_width_v1_D{D}"
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("val_bpc") is not None:
                continue
        t0 = time.time(); print(f"=== width D={D} start ===", flush=True)
        try:
            torch.manual_seed(cfg["seed"])
            m = MultiMatrixStepLM(data["vocab"], D=D, n_mats=cfg["n_mats"],
                                  inner_steps=cfg["inner"], norm=cfg["norm"],
                                  seed=cfg["seed"], feedback=cfg["feedback"],
                                  activation=cfg["activation"], e_in=cfg["e_in"]).to(device)
            actual = sum(p.numel() for p in m.parameters())
            assert actual == m.params(), (actual, m.params())
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=500, weight_decay=cfg["weight_decay"],
                                 ema_decay=cfg["ema_decay"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "scaling_width_v1", "name": f"D{D}", "tag": tag, **cfg,
                   "topology": "K2_M2_I2", "trainer": "cuda_graph_v1",
                   "params": m.params(), "mac_per_token_approx": m.mac_per_token(),
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(m.mac_per_token() <= 294912),
                   "state_floats": D,
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived width-scaling diagnostic (K2 M2 I2, e_in32); NOT Original ARC; single seed; 2k steps; D>315 is over-target-budget."}
        except Exception as exc:
            rec = {"study": "scaling_width_v1", "name": f"D{D}", "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== width D={D} done val={rec['val_bpc']} test={rec['test_bpc']} params={rec['params']} mac={rec['mac_per_token_approx']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
