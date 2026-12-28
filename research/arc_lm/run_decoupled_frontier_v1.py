"""Target-budget decoupled state/parameter frontier sweep (derived).

State dimension D is decoupled from transition rank r and embedding/head
bottleneck e.  Configs target params <= 298,368 and MAC/token <= 294,912
(0.1x byte Transformer baseline) while exploring wide state D=512..1024,
RMSNorm, and nonlinear bottleneck transition.
"""
from __future__ import annotations
import json
import math
import time
from pathlib import Path
import torch

from decoupled_step_lm_v1 import train_decoupled
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CONFIGS = [
    ("D512_r128_e16_rms",        dict(D=512,  rank=128, e=16, norm="rms")),
    ("D512_r128_e32_rms",        dict(D=512,  rank=128, e=32, norm="rms")),
    ("D512_r128_e16_rms_idlr",   dict(D=512,  rank=128, e=16, norm="rms", param="identity_lowrank")),
    ("D512_r96_e16_rms",         dict(D=512,  rank=96,  e=16, norm="rms")),
    ("D512_r96_e32_rms",         dict(D=512,  rank=96,  e=32, norm="rms")),
    ("D512_r96_e64_rms",         dict(D=512,  rank=96,  e=64, norm="rms")),
    ("D512_r96_e64_rms_bottle",  dict(D=512,  rank=96,  e=64, norm="rms", param="bottleneck")),
    ("D512_r128_e16_rms_bottle", dict(D=512,  rank=128, e=16, norm="rms", param="bottleneck")),
    ("D512_r64_e16_rms",         dict(D=512,  rank=64,  e=16, norm="rms")),
    ("D768_r64_e32_rms",         dict(D=768,  rank=64,  e=32, norm="rms")),
    ("D768_r64_e16_rms",         dict(D=768,  rank=64,  e=16, norm="rms")),
    ("D768_r64_e32_rms_bottle",  dict(D=768,  rank=64,  e=32, norm="rms", param="bottleneck")),
    ("D1024_r32_e32_rms",        dict(D=1024, rank=32,  e=32, norm="rms")),
    ("D1024_r48_e16_rms",        dict(D=1024, rank=48,  e=16, norm="rms")),
    ("D1024_r64_e16_rms",        dict(D=1024, rank=64,  e=16, norm="rms")),
]

DEFAULTS = dict(steps=2000, seq=64, batch=16, lr=0.0005, lr_min=0.00005, seed=0,
                inner=2, param="lowrank", norm="none", activation="gelu", feedback=1.0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, kw in CONFIGS:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"decoupled_frontier_v1_{name}"
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            m = train_decoupled(data, cfg["steps"], device, D=cfg["D"], rank=cfg["rank"],
                                e=cfg["e"], inner=cfg["inner"], lr=cfg["lr"], lr_min=cfg["lr_min"],
                                batch=cfg["batch"], seq=cfg["seq"], seed=cfg["seed"],
                                param=cfg["param"], norm=cfg["norm"], activation=cfg["activation"],
                                feedback=cfg["feedback"], verbose=False)
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            mac = m.mac_per_token()
            rec = {"study": "decoupled_frontier_v1", "name": name, "tag": tag, **cfg,
                   "params": m.params(), "mac_per_token_approx": mac,
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(mac <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None}
        except Exception as exc:
            rec = {"study": "decoupled_frontier_v1", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        summary.append(rec)
        (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} "
              f"params={rec['params']} mac={rec['mac_per_token_approx']} err={rec['error']} "
              f"wall={rec['wall_seconds']:.0f}s ===", flush=True)
    ok = [r for r in summary if isinstance(r.get("val_bpc"), (int, float)) and not math.isnan(r["val_bpc"])]
    ok.sort(key=lambda r: r["val_bpc"])
    (RESULTS / "decoupled_frontier_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"], "mac": r["mac_per_token_approx"]} for r in ok], indent=2))


if __name__ == "__main__":
    main()
