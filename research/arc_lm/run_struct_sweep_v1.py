"""Sweep over structured full-rank transitions (butterfly / monarch) step-LM."""
from __future__ import annotations
import json
import math
import time
from pathlib import Path
import torch

from structured_step_lm_v1 import train_struct
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CONFIGS = [
    ("D512_bfly_rms_in2",       dict(width=512, mix="butterfly", inner=2, norm="rms")),
    ("D512_bfly_no_rms_in2",    dict(width=512, mix="butterfly", inner=2, norm="none")),
    ("D512_bfly_rms_in4",       dict(width=512, mix="butterfly", inner=4, norm="rms")),
    ("D512_bfly_rms_in8",       dict(width=512, mix="butterfly", inner=8, norm="rms")),
    ("D512_monarch_b16_rms_in2", dict(width=512, mix="monarch", block=16, inner=2, norm="rms")),
    ("D512_monarch_b16_rms_in4", dict(width=512, mix="monarch", block=16, inner=4, norm="rms")),
    ("D512_monarch_b8_rms_in2",  dict(width=512, mix="monarch", block=8, inner=2, norm="rms")),
    ("D384_monarch_b16_rms_in2", dict(width=384, mix="monarch", block=16, inner=2, norm="rms")),
    ("D768_bfly_e16_rms_in2",   dict(width=768, mix="butterfly", e=16, inner=2, norm="rms")),
    ("D768_monarch_b16_e16_rms_in2", dict(width=768, mix="monarch", block=16, e=16, inner=2, norm="rms")),
    ("D1024_bfly_e16_rms_in2",  dict(width=1024, mix="butterfly", e=16, inner=2, norm="rms")),
]
DEFAULTS = dict(steps=2000, seq=64, batch=16, lr=0.0005, lr_min=0.00005, seed=0,
                block=16, e=0, feedback=1.0, clip=1.0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, kw in CONFIGS:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"struct_sweep_v1_{name}"
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            m = train_struct(data, cfg["steps"], device, width=cfg["width"], mix=cfg["mix"],
                             block=cfg["block"], inner=cfg["inner"], lr=cfg["lr"],
                             lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                             seed=cfg["seed"], norm=cfg["norm"], e=cfg["e"],
                             feedback=cfg["feedback"], clip=cfg["clip"], verbose=False)
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            mac = m.mac_per_token()
            rec = {"study": "struct_sweep_v1", "name": name, "tag": tag, **cfg,
                   "params": m.params(), "mac_per_token_approx": mac,
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(mac <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None}
        except Exception as exc:
            rec = {"study": "struct_sweep_v1", "name": name, "tag": tag, **cfg,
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
    (RESULTS / "struct_sweep_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"], "mac": r["mac_per_token_approx"]} for r in ok], indent=2))


if __name__ == "__main__":
    main()
