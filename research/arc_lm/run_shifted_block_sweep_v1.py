"""Sweep shifted-block full-rank sparse transition within both targets (derived)."""
from __future__ import annotations
import json
import time
from pathlib import Path
import torch

from shifted_block_step_lm_v1 import train_sb
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CONFIGS = [
    ("D512_b64_rms_in4",      dict(width=512, block=64, inner=4, norm="rms")),
    ("D512_b64_rms_in2",      dict(width=512, block=64, inner=2, norm="rms")),
    ("D448_b64_rms_in6",      dict(width=448, block=64, inner=6, norm="rms")),
    ("D512_b32_rms_in9",      dict(width=512, block=32, inner=9, norm="rms")),
    ("D512_b128_e127_rms_in2", dict(width=512, block=128, e=127, inner=2, norm="rms")),
    ("D512_b64_rms_in4_shift33", dict(width=512, block=64, inner=4, norm="rms", shift=33)),
    ("D512_b64_none_in4",     dict(width=512, block=64, inner=4, norm="none")),
    ("D512_b64_e16_rms_in8",  dict(width=512, block=64, e=16, inner=8, norm="rms")),
    ("D384_b64_rms_in7",      dict(width=384, block=64, inner=7, norm="rms")),
    ("D512_b64_rms_in4_lr1e-3", dict(width=512, block=64, inner=4, norm="rms", lr=0.001, lr_min=0.0001)),
]
DEFAULTS = dict(steps=2000, seq=64, batch=16, lr=0.0005, lr_min=0.00005, seed=0,
                norm="rms", e=0, activation="gelu", feedback=1.0, clip=1.0, shift=1)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, kw in CONFIGS:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"shifted_block_sweep_v1_{name}"
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            m = train_sb(data, cfg["steps"], device, width=cfg["width"], block=cfg["block"],
                         inner=cfg["inner"], lr=cfg["lr"], lr_min=cfg["lr_min"],
                         batch=cfg["batch"], seq=cfg["seq"], seed=cfg["seed"],
                         norm=cfg["norm"], e=cfg["e"], activation=cfg["activation"],
                         feedback=cfg["feedback"], clip=cfg["clip"], shift=cfg["shift"],
                         verbose=True)
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            mac = m.mac_per_token()
            rec = {"study": "shifted_block_sweep_v1", "name": name, "tag": tag, **cfg,
                   "params": m.params(), "mac_per_token_approx": mac,
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(mac <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived architecture (shifted-block transition, full or bottleneck I/O); NOT Original ARC; single seed; short-horizon comparison."}
        except Exception as exc:
            rec = {"study": "shifted_block_sweep_v1", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        summary.append(rec)
        (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} "
              f"params={rec['params']} mac={rec['mac_per_token_approx']} err={rec['error']} "
              f"wall={rec['wall_seconds']:.0f}s ===", flush=True)
    ok = [r for r in summary if isinstance(r.get("val_bpc"), (int, float))]
    ok.sort(key=lambda r: r["val_bpc"])
    (RESULTS / "shifted_block_sweep_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"], "mac": r["mac_per_token_approx"],
                       "within": r.get("within_target_params") and r.get("within_target_mac"),
                       "wall": round(r["wall_seconds"])} for r in ok], indent=2))


if __name__ == "__main__":
    main()
