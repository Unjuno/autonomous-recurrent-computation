"""Follow-up sweep from the RMSNorm lead (w512_rmsnorm beat baseline by -0.022 bpc).

Explores normalization placement/type, activation with norm, and combinations
with low-rank / tied / residual at w256 (fast relative comparison).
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
    ("rms_z",           dict(norm="rms", norm_place="z")),
    ("rms_pre",         dict(norm="rms", norm_place="pre")),
    ("rms_state",       dict(norm="rms", norm_place="state")),
    ("rms_pre_z",       dict(norm="rms", norm_place="pre_z")),
    ("layer_z",         dict(norm="layer", norm_place="z")),
    ("rms_z_noaffine",  dict(norm="rms", norm_place="z", norm_affine=False)),
    ("rms_z_relu2",     dict(norm="rms", norm_place="z", activation="relu2")),
    ("rms_z_swish",     dict(norm="rms", norm_place="z", activation="swish")),
    ("rms_z_lowrank128", dict(norm="rms", norm_place="z", param="lowrank", rank=128)),
    ("rms_z_lowrank64", dict(norm="rms", norm_place="z", param="lowrank", rank=64)),
    ("rms_z_tie",       dict(norm="rms", norm_place="z", tie=True)),
    ("rms_z_residual",  dict(norm="rms", norm_place="z", residual=True)),
    ("rms_z_lr1e-3",    dict(norm="rms", norm_place="z", lr=0.001, lr_min=0.0001)),
    ("rms_z_inner4",    dict(norm="rms", norm_place="z", inner=4)),
]

DEFAULTS = dict(steps=2000, seq=64, batch=16, lr=0.0005, lr_min=0.00005, seed=0,
                schedule="cosine", param="dense", rank=128, norm="none", norm_place="z",
                norm_affine=True, residual=False, tie=False, activation="gelu",
                feedback=1.0, inner=2)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, kw in CONFIGS:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"norm_sweep_v1_w{cfg['width']}_{name}" if "width" in cfg else f"norm_sweep_v1_w256_{name}"
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            m = train_arch(data, cfg["steps"], device,
                           width=256, inner=cfg["inner"], lr=cfg["lr"], lr_min=cfg["lr_min"],
                           # (width fixed to 256 in this sweep)
                           batch=cfg["batch"], seq=cfg["seq"], seed=cfg["seed"],
                           schedule=cfg["schedule"], param=cfg["param"], rank=cfg["rank"],
                           norm=cfg["norm"], norm_place=cfg["norm_place"],
                           norm_affine=cfg["norm_affine"], residual=cfg["residual"],
                           tie=cfg["tie"], activation=cfg["activation"],
                           feedback=cfg["feedback"], verbose=False)
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "norm_sweep_v1", "name": name, "tag": tag, "width": 256, **cfg,
                   "params": m.params(), "mac_per_token_approx": m.mac_per_token(),
                   "val_bpc": bpc(va), "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None}
        except Exception as exc:
            rec = {"study": "norm_sweep_v1", "name": name, "tag": tag, "width": 256, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        summary.append(rec)
        (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} params={rec['params']} "
              f"err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)
    ok = [r for r in summary if isinstance(r.get("val_bpc"), (int, float)) and not math.isnan(r["val_bpc"])]
    ok.sort(key=lambda r: r["val_bpc"])
    (RESULTS / "norm_sweep_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"], "mac": r["mac_per_token_approx"]} for r in ok], indent=2))


if __name__ == "__main__":
    main()