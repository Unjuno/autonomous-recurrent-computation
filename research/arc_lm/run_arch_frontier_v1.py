"""Target-budget architecture frontier sweep (derived architecture).

All configs are sized to probe the final accounting targets
(params <= 298,368 and approx MAC/token <= 294,912, i.e. <= 0.1x the byte
Transformer baseline d384 L2 ff1024 ctx64).  Compares:
  - RMSNorm at target widths (w272 / w320) against dense controls
  - low-rank transition W = A B with RMSNorm (parameter reduction + depth reuse)
  - bottleneck nonlinear transition h -> act(W1 h) -> W2 h (parameter-based block)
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

# (name, width, kwargs)
CONFIGS = [
    ("w272_dense",              272, dict()),
    ("w272_rms",                272, dict(norm="rms", norm_place="z")),
    ("w320_dense",              320, dict()),
    ("w320_rms",                320, dict(norm="rms", norm_place="z")),
    ("w272_lowrank_r128_rms",   272, dict(param="lowrank", rank=128, norm="rms", norm_place="z")),
    ("w320_lowrank_r128_rms",   320, dict(param="lowrank", rank=128, norm="rms", norm_place="z")),
    ("w320_bottleneck_r128_rms", 320, dict(param="bottleneck", rank=128, norm="rms", norm_place="z")),
    ("w256_bottleneck_r128",    256, dict(param="bottleneck", rank=128)),
    ("w256_bottleneck_r128_rms", 256, dict(param="bottleneck", rank=128, norm="rms", norm_place="z")),
    ("w256_bottleneck_r64_rms", 256, dict(param="bottleneck", rank=64, norm="rms", norm_place="z")),
    ("w256_bottleneck_r64_rms_in4", 256, dict(param="bottleneck", rank=64, norm="rms", norm_place="z", inner=4)),
    ("w384_lowrank_r64_rms",    384, dict(param="lowrank", rank=64, norm="rms", norm_place="z")),
    ("w384_lowrank_r64_rms_in4", 384, dict(param="lowrank", rank=64, norm="rms", norm_place="z", inner=4)),
    ("w384_lowrank_r96_rms",    384, dict(param="lowrank", rank=96, norm="rms", norm_place="z")),
    ("w384_bottleneck_r96_rms", 384, dict(param="bottleneck", rank=96, norm="rms", norm_place="z")),
    ("w384_bottleneck_r64_rms_in4", 384, dict(param="bottleneck", rank=64, norm="rms", norm_place="z", inner=4)),
]

DEFAULTS = dict(steps=2000, seq=64, batch=16, lr=0.0005, lr_min=0.00005, seed=0,
                schedule="cosine", warmup=0, activation="gelu", feedback=1.0,
                clip=1.0, inner=2, param="dense", rank=128, norm="none",
                norm_place="z", norm_affine=True, residual=False, tie=False)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, width, kw in CONFIGS:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"arch_frontier_v1_{name}"
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            m = train_arch(data, cfg["steps"], device, width=width, inner=cfg["inner"],
                           lr=cfg["lr"], lr_min=cfg["lr_min"], batch=cfg["batch"],
                           seq=cfg["seq"], seed=cfg["seed"], schedule=cfg["schedule"],
                           warmup=cfg["warmup"], activation=cfg["activation"],
                           init_scale=1.0, feedback=cfg["feedback"], clip=cfg["clip"],
                           param=cfg["param"], rank=cfg["rank"], norm=cfg["norm"],
                           norm_place=cfg["norm_place"], norm_affine=cfg["norm_affine"],
                           residual=cfg["residual"], tie=cfg["tie"], verbose=False)
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            head_mac = width * data["vocab"]
            trans_mac = m.mac_per_token()
            mac_total = trans_mac + head_mac
            rec = {"study": "arch_frontier_v1", "name": name, "tag": tag, "width": width,
                   **cfg, "params": m.params(), "mac_transition": trans_mac,
                   "mac_total_approx": mac_total,
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(mac_total <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None}
        except Exception as exc:
            rec = {"study": "arch_frontier_v1", "name": name, "tag": tag, "width": width,
                   **cfg, "params": None, "mac_transition": None, "mac_total_approx": None,
                   "val_bpc": None, "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        summary.append(rec)
        (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} "
              f"params={rec['params']} mac={rec['mac_total_approx']} err={rec['error']} "
              f"wall={rec['wall_seconds']:.0f}s ===", flush=True)
    ok = [r for r in summary if isinstance(r.get("val_bpc"), (int, float)) and not math.isnan(r["val_bpc"])]
    ok.sort(key=lambda r: r["val_bpc"])
    (RESULTS / "arch_frontier_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"], "mac": r["mac_total_approx"]} for r in ok], indent=2))


if __name__ == "__main__":
    main()
