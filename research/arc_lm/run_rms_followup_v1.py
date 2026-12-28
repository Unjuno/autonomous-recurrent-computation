"""Prioritized follow-up on the RMSNorm lead (derived architecture).

Compact high-value subset from the stopped norm sweep + depth/LR interaction:
depth reuse (inner 4/8), relu2/swish under norm, no-affine gamma, residual+norm,
higher LR, feedback=0, and w320/w512 depth/LR promotion.
"""
from __future__ import annotations
import json
import math
import time
from pathlib import Path
import torch

from arc_step_lm_bytes_arch_v1 import train_arch
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CONFIGS = [
    ("w256_rms_in4",        dict(width=256, inner=4)),
    ("w256_rms_relu2",      dict(width=256, inner=2, activation="relu2")),
    ("w256_rms_lr1e-3",     dict(width=256, inner=2, lr=0.001, lr_min=0.0001)),
    ("w256_rms_noaffine",   dict(width=256, inner=2, norm_affine=False)),
    ("w256_rms_residual",   dict(width=256, inner=2, residual=True)),
    ("w256_rms_swish",      dict(width=256, inner=2, activation="swish")),
    ("w256_rms_in8",        dict(width=256, inner=8)),
    ("w256_rms_fb0",        dict(width=256, inner=2, feedback=0.0)),
    ("w512_rms_in4",        dict(width=512, inner=4)),
    ("w512_rms_lr1e-3",     dict(width=512, inner=2, lr=0.001, lr_min=0.0001)),
    ("w320_rms_in4",        dict(width=320, inner=4)),
    ("w320_rms_lr1e-3",     dict(width=320, inner=2, lr=0.001, lr_min=0.0001)),
]
DEFAULTS = dict(steps=2000, seq=64, batch=16, lr=0.0005, lr_min=0.00005, seed=0,
                schedule="cosine", warmup=0, param="dense", rank=128, norm="rms",
                norm_place="z", norm_affine=True, residual=False, tie=False,
                activation="gelu", feedback=1.0, clip=1.0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, kw in CONFIGS:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"rms_followup_v1_{name}"
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            m = train_arch(data, cfg["steps"], device, width=cfg["width"], inner=cfg["inner"],
                           lr=cfg["lr"], lr_min=cfg["lr_min"], batch=cfg["batch"],
                           seq=cfg["seq"], seed=cfg["seed"], schedule=cfg["schedule"],
                           warmup=cfg["warmup"], activation=cfg["activation"],
                           init_scale=1.0, feedback=cfg["feedback"], clip=cfg["clip"],
                           param=cfg["param"], rank=cfg["rank"], norm=cfg["norm"],
                           norm_place=cfg["norm_place"], norm_affine=cfg["norm_affine"],
                           residual=cfg["residual"], tie=cfg["tie"], verbose=False)
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            mac = m.mac_per_token() + cfg["width"] * data["vocab"]
            rec = {"study": "rms_followup_v1", "name": name, "tag": tag, **cfg,
                   "params": m.params(), "mac_total_approx": mac,
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(mac <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None}
        except Exception as exc:
            rec = {"study": "rms_followup_v1", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_total_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        summary.append(rec)
        (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} "
              f"params={rec['params']} mac={rec['mac_total_approx']} err={rec['error']} "
              f"wall={rec['wall_seconds']:.0f}s ===", flush=True)
    ok = [r for r in summary if isinstance(r.get("val_bpc"), (int, float)) and not math.isnan(r["val_bpc"])]
    ok.sort(key=lambda r: r["val_bpc"])
    (RESULTS / "rms_followup_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"], "mac": r["mac_total_approx"]} for r in ok], indent=2))


if __name__ == "__main__":
    main()
