"""Target-budget sweep: dense wide state + bottleneck I/O + inner=1 (derived).

Key insight: with inner=1 the dense transition costs D^2 MAC (not 2*D^2), so a
wide D=448..512 state fits MAC<=294,912; bottleneck e-dim embedding/head keeps
params<=298,368. This mirrors the decoupled step-LM accounting (transition +
emb_up + head_down + head_out MACs; token lookup table read counted as 0 MAC,
same as all prior records).

Derived architecture only; NOT Original ARC.
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import torch

from decoupled_step_lm_v1 import DecoupledStepLM, train_decoupled
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CONFIGS = [
    ("D448_e64_rms_in1",  dict(D=448, e=64, inner=1, norm="rms")),
    ("D512_e16_rms_in1",  dict(D=512, e=16, inner=1, norm="rms")),
    ("D480_e40_rms_in1",  dict(D=480, e=40, inner=1, norm="rms")),
    ("D512_e20_rms_in1",  dict(D=512, e=20, inner=1, norm="rms")),
    ("D512_e32_rms_in1",  dict(D=512, e=32, inner=1, norm="rms")),
    ("D512_e64_rms_in1",  dict(D=512, e=64, inner=1, norm="rms")),
    ("D512_e16_none_in1", dict(D=512, e=16, inner=1, norm="none")),
    ("D384_e64_rms_in1",  dict(D=384, e=64, inner=1, norm="rms")),
    ("D416_e64_rms_in1",  dict(D=416, e=64, inner=1, norm="rms")),
    ("D368_e16_rms_in2",  dict(D=368, e=16, inner=2, norm="rms")),
    ("D512_e16_rms_in2",  dict(D=512, e=16, inner=2, norm="rms")),
]
DEFAULTS = dict(steps=2000, seq=64, batch=16, lr=0.0005, lr_min=0.00005, seed=0,
                clip=1.0, feedback=1.0, activation="gelu", param="dense", rank=64)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, kw in CONFIGS:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"dense_io_sweep_v1_{name}"
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            m = train_decoupled(data, cfg["steps"], device, D=cfg["D"], rank=cfg["rank"],
                                e=cfg["e"], inner=cfg["inner"], lr=cfg["lr"],
                                lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                seed=cfg["seed"], param=cfg["param"], norm=cfg["norm"],
                                activation=cfg["activation"], feedback=cfg["feedback"],
                                clip=cfg["clip"], verbose=True)
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            mac = m.mac_per_token()
            rec = {"study": "dense_io_sweep_v1", "name": name, "tag": tag, **cfg,
                   "params": m.params(), "mac_per_token_approx": mac,
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(mac <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived architecture (dense wide state, bottleneck I/O, inner=1); NOT Original ARC; single seed; short-horizon comparison."}
        except Exception as exc:
            rec = {"study": "dense_io_sweep_v1", "name": name, "tag": tag, **cfg,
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
    (RESULTS / "dense_io_sweep_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"], "mac": r["mac_per_token_approx"],
                       "within": r.get("within_target_params"), "wall": round(r["wall_seconds"])}
                      for r in ok], indent=2))


if __name__ == "__main__":
    main()
