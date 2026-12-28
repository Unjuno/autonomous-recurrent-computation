"""Sweep over Kronecker/tensor-train factorized dense recurrence step-LM.

Targets the accounting budget (params <= 298,368 / MAC <= 294,912) while keeping
state width large via structured full-rank transitions (sum of Kronecker terms)
and optional embedding/head bottleneck e.
"""
from __future__ import annotations
import json
import math
import time
from pathlib import Path
import torch

from kron_step_lm_v1 import train_kron, KronStepLM, factorize
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

# (name, kwargs)
CONFIGS = [
    ("D512_k1_rms",        dict(width=512, terms=1, norm="rms")),
    ("D512_k2_rms",        dict(width=512, terms=2, norm="rms")),
    ("D512_k3_rms",        dict(width=512, terms=3, norm="rms")),
    ("D512_k4_rms",        dict(width=512, terms=4, norm="rms")),
    ("D512_k3_no_rms",     dict(width=512, terms=3, norm="none")),
    ("D384_k4_rms",        dict(width=384, terms=4, norm="rms")),
    ("D384_k6_rms",        dict(width=384, terms=6, norm="rms")),
    ("D384_k8_rms",        dict(width=384, terms=8, norm="rms")),
    ("D320_k4_rms",        dict(width=320, terms=4, norm="rms")),
    ("D320_k8_rms",        dict(width=320, terms=8, norm="rms")),
    ("D256_k4_rms",        dict(width=256, terms=4, norm="rms")),
    ("D256_k8_rms",        dict(width=256, terms=8, norm="rms")),
    ("D768_k2_e16_rms",    dict(width=768, terms=2, e=16, norm="rms")),
    ("D768_k3_e16_rms",    dict(width=768, terms=3, e=16, norm="rms")),
    ("D1024_k1_e16_rms",   dict(width=1024, terms=1, e=16, norm="rms")),
    ("D1024_k2_e16_rms",   dict(width=1024, terms=2, e=16, norm="rms")),
    ("D1024_k1_e32_rms",   dict(width=1024, terms=1, e=32, norm="rms")),
]

DEFAULTS = dict(steps=2000, seq=64, batch=16, lr=0.0005, lr_min=0.00005, seed=0,
                inner=2, activation="gelu", feedback=1.0, clip=1.0, init_scale=None, e=0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, kw in CONFIGS:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"kron_sweep_v1_{name}"
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            m = train_kron(data, cfg["steps"], device, width=cfg["width"], terms=cfg["terms"],
                           inner=cfg["inner"], lr=cfg["lr"], lr_min=cfg["lr_min"],
                           batch=cfg["batch"], seq=cfg["seq"], seed=cfg["seed"],
                           norm=cfg["norm"], e=cfg["e"], activation=cfg["activation"],
                           feedback=cfg["feedback"], clip=cfg["clip"],
                           init_scale=cfg["init_scale"], verbose=False)
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            mac = m.mac_per_token()
            rec = {"study": "kron_sweep_v1", "name": name, "tag": tag, **cfg,
                   "factors": [m.P, m.Q], "params": m.params(),
                   "mac_per_token_approx": mac,
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(mac <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None}
        except Exception as exc:
            rec = {"study": "kron_sweep_v1", "name": name, "tag": tag, **cfg,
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
    (RESULTS / "kron_sweep_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"], "mac": r["mac_per_token_approx"]} for r in ok], indent=2))


if __name__ == "__main__":
    main()
