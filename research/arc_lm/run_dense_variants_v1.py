"""Targeted target-budget dense variants: max-width full-IO, one-side full I/O,
and nonlinear/initialized I/O bottlenecks (derived architecture)."""
from __future__ import annotations
import json
import time
from pathlib import Path
import torch

from dense_io_step_lm_v1 import train_dense_io
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CONFIGS = [
    ("D325_in2_full_rms", dict(D=325, e=0, inner=2, io_mode="full", norm="rms")),
    ("D344_in1_full_rms", dict(D=344, e=0, inner=1, io_mode="full", norm="rms")),
    ("D368_in1_inputfull_e109_rms", dict(D=368, e=109, inner=1, io_mode="input_full", norm="rms")),
    ("D368_in1_headfull_e109_rms", dict(D=368, e=109, inner=1, io_mode="head_full", norm="rms")),
    ("D352_in1_inputfull_e137_rms", dict(D=352, e=137, inner=1, io_mode="input_full", norm="rms")),
    ("D352_in1_headfull_e137_rms", dict(D=352, e=137, inner=1, io_mode="head_full", norm="rms")),
    ("D400_in1_both_e104_headnonlin", dict(D=400, e=104, inner=1, io_mode="both", norm="rms", head_nonlin=True)),
    ("D400_in1_both_e104_inputnonlin", dict(D=400, e=104, inner=1, io_mode="both", norm="rms", input_nonlin=True)),
    ("D400_in1_both_e104_bothnonlin", dict(D=400, e=104, inner=1, io_mode="both", norm="rms", head_nonlin=True, input_nonlin=True)),
    ("D400_in1_both_e104_headinitmatch", dict(D=400, e=104, inner=1, io_mode="both", norm="rms", head_init_match=True)),
    ("D432_in1_both_e80_headnonlin", dict(D=432, e=80, inner=1, io_mode="both", norm="rms", head_nonlin=True)),
    ("D400_in1_both_e104_headnonlin_match", dict(D=400, e=104, inner=1, io_mode="both", norm="rms", head_nonlin=True, head_init_match=True)),
]
DEFAULTS = dict(steps=2000, seq=64, batch=16, lr=0.0005, lr_min=0.00005, seed=0,
                feedback=1.0, activation="gelu", clip=1.0, norm="rms",
                head_nonlin=False, input_nonlin=False, head_init_match=False)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, kw in CONFIGS:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"dense_variants_v1_{name}"
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            m = train_dense_io(data, cfg["steps"], device, D=cfg["D"], e=cfg["e"],
                               inner=cfg["inner"], io_mode=cfg["io_mode"], norm=cfg["norm"],
                               lr=cfg["lr"], lr_min=cfg["lr_min"], batch=cfg["batch"],
                               seq=cfg["seq"], seed=cfg["seed"], feedback=cfg["feedback"],
                               activation=cfg["activation"], clip=cfg["clip"],
                               head_nonlin=cfg["head_nonlin"], input_nonlin=cfg["input_nonlin"],
                               head_init_match=cfg["head_init_match"], verbose=True)
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            mac = m.mac_per_token()
            rec = {"study": "dense_variants_v1", "name": name, "tag": tag, **cfg,
                   "params": m.params(), "mac_per_token_approx": mac,
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(mac <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived architecture (dense transition, I/O mode variants); NOT Original ARC; single seed; short-horizon comparison."}
        except Exception as exc:
            rec = {"study": "dense_variants_v1", "name": name, "tag": tag, **cfg,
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
    (RESULTS / "dense_variants_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"], "mac": r["mac_per_token_approx"],
                       "within": r.get("within_target_params") and r.get("within_target_mac"),
                       "wall": round(r["wall_seconds"])} for r in ok], indent=2))


if __name__ == "__main__":
    main()
