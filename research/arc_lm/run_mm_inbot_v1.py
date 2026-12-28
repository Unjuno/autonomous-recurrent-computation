"""Input bottleneck / dual bottleneck widening sweep at lr3e-3 + EMA0.99 (derived).

Input bottleneck (e_in) compresses the 256-byte embedding to rank e_in before
projecting to width D, freeing params for wider dense transitions. Closing the
output head bottleneck (e) frees even more params/MAC. All configs are checked
target-compliant (params<=298368, MAC<=294912).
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
    ("in16_D270", dict(D=270, n_mats=3, inner=3, e_in=16)),
    ("in8_D272", dict(D=272, n_mats=3, inner=3, e_in=8)),
    ("in16_eh64_D290", dict(D=290, n_mats=3, inner=3, e_in=16, e=64)),
    ("in32_eh64_D286", dict(D=286, n_mats=3, inner=3, e_in=32, e=64)),
    ("in4_D273", dict(D=273, n_mats=3, inner=3, e_in=4)),
    ("in24_D268", dict(D=268, n_mats=3, inner=3, e_in=24)),
    ("in16_eh32_D300", dict(D=300, n_mats=3, inner=3, e_in=16, e=32)),
    ("K4_M3_D253_in16_eh64", dict(D=253, n_mats=3, inner=4, e_in=16, e=64)),
    ("K3_M2_D291_in16_eh64", dict(D=291, n_mats=2, inner=3, e_in=16, e=64)),
]
DEFAULTS = dict(steps=2000, seq=64, batch=16, lr=0.003, lr_min=0.0003, seed=0,
                norm="rms", feedback=1.0, activation="gelu", clip=1.0,
                ema_decay=0.99, weight_decay=0.0)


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
    summary = []
    for name, kw in configs:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"mm_inbot_v1_{name}"
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("val_bpc") is not None:
                summary.append(prev)
                continue
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            torch.manual_seed(cfg["seed"])
            m = MultiMatrixStepLM(data["vocab"], D=cfg["D"], n_mats=cfg["n_mats"],
                                  inner_steps=cfg["inner"], norm=cfg["norm"],
                                  seed=cfg["seed"], feedback=cfg["feedback"],
                                  activation=cfg["activation"], e=cfg.get("e", 0),
                                  e_in=cfg.get("e_in", 0)).to(device)
            actual = sum(p.numel() for p in m.parameters())
            assert actual == m.params(), (actual, m.params())
            assert m.params() <= 298368 and m.mac_per_token() <= 294912
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=500, weight_decay=cfg["weight_decay"],
                                 ema_decay=cfg["ema_decay"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "mm_inbot_v1", "name": name, "tag": tag, **cfg,
                   "e": cfg.get("e", 0), "e_in": cfg.get("e_in", 0),
                   "trainer": "cuda_graph_v1", "params": m.params(),
                   "mac_per_token_approx": m.mac_per_token(),
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(m.mac_per_token() <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived architecture input/head bottleneck widening sweep; NOT Original ARC; single seed; short-horizon comparison."}
        except Exception as exc:
            rec = {"study": "mm_inbot_v1", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        summary.append(rec)
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} params={rec['params']} mac={rec['mac_per_token_approx']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
