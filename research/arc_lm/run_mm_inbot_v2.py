"""Fine sweep of input-bottleneck rank e_in / max width D at lr3e-3 + EMA0.99.

Each config uses the max D (for M3 K3 full head) satisfying params<=298368 and
MAC<=294912. Best so far: e_in=32, D=266 (2.4750/2.3615).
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
    ("e28_D267", dict(D=267, e_in=28)),
    ("e30_D266", dict(D=266, e_in=30)),
    ("e34_D265", dict(D=265, e_in=34)),
    ("e36_D265", dict(D=265, e_in=36)),
    ("e40_D264", dict(D=264, e_in=40)),
    ("e44_D263", dict(D=263, e_in=44)),
    ("e48_D261", dict(D=261, e_in=48)),
]
DEFAULTS = dict(n_mats=3, inner=3, steps=2000, seq=64, batch=16, lr=0.003,
                lr_min=0.0003, seed=0, norm="rms", feedback=1.0, activation="gelu",
                clip=1.0, ema_decay=0.99, weight_decay=0.0)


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
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"mm_inbot_v2_{name}"
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("val_bpc") is not None:
                continue
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            torch.manual_seed(cfg["seed"])
            m = MultiMatrixStepLM(data["vocab"], D=cfg["D"], n_mats=cfg["n_mats"],
                                  inner_steps=cfg["inner"], norm=cfg["norm"],
                                  seed=cfg["seed"], feedback=cfg["feedback"],
                                  activation=cfg["activation"], e_in=cfg["e_in"]).to(device)
            assert sum(p.numel() for p in m.parameters()) == m.params()
            assert m.params() <= 298368 and m.mac_per_token() <= 294912
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=500, weight_decay=cfg["weight_decay"],
                                 ema_decay=cfg["ema_decay"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "mm_inbot_v2", "name": name, "tag": tag, **cfg,
                   "trainer": "cuda_graph_v1", "params": m.params(),
                   "mac_per_token_approx": m.mac_per_token(),
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(m.mac_per_token() <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived architecture input-bottleneck rank sweep; NOT Original ARC; single seed; short-horizon comparison."}
        except Exception as exc:
            rec = {"study": "mm_inbot_v2", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} params={rec['params']} mac={rec['mac_per_token_approx']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
