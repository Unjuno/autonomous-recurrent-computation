"""2k-step sweep of gated diagonal recurrent byte step-LM variants (derived)."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import torch

from gated_diag_step_lm_v1 import GatedDiagStepLM
from fast_graph_train_v1 import train_model_fast
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CONFIGS = [
    ("D900_e32_noout", dict(D=900, e_in=32, out_gate=False, rms_y=False)),
    ("D768_e32_out_norm", dict(D=768, e_in=32, out_gate=True, rms_y=True)),
    ("D768_e32_out_nonorm", dict(D=768, e_in=32, out_gate=True, rms_y=False)),
    ("D512_e32_out_norm", dict(D=512, e_in=32, out_gate=True, rms_y=True)),
    ("D810_e32_out_norm", dict(D=810, e_in=32, out_gate=True, rms_y=True)),
    ("D600_e32_out_norm", dict(D=600, e_in=32, out_gate=True, rms_y=True)),
]
DEFAULTS = dict(steps=2000, seq=64, batch=16, lr=0.003, lr_min=0.0003, seed=0,
                ema_decay=0.99, weight_decay=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    configs = CONFIGS
    if args.only:
        wanted = set(args.only.split(","))
        configs = [c for c in CONFIGS if c[0] in wanted]
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    for name, kw in configs:
        cfg = dict(DEFAULTS); cfg.update(kw)
        tag = f"gated_diag_v1_{name}"
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("val_bpc") is not None:
                continue
        t0 = time.time(); print(f"=== {name} start ===", flush=True)
        try:
            torch.manual_seed(cfg["seed"])
            m = GatedDiagStepLM(256, D=cfg["D"], e_in=cfg["e_in"],
                                out_gate=cfg["out_gate"], rms_y=cfg["rms_y"],
                                seed=cfg["seed"]).to(device)
            actual = sum(p.numel() for p in m.parameters())
            assert actual == m.params(), (actual, m.params())
            assert m.params() <= 298368 and m.mac_per_token() <= 294912, (m.params(), m.mac_per_token())
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=1.0, verbose=True,
                                 log_every=500, weight_decay=cfg["weight_decay"],
                                 ema_decay=cfg["ema_decay"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "gated_diag_v1", "name": name, "tag": tag, **cfg,
                   "trainer": "cuda_graph_v1", "params": m.params(),
                   "mac_per_token_approx": m.mac_per_token(),
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(m.mac_per_token() <= 294912),
                   "state_floats": cfg["D"],
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived gated diagonal recurrent byte LM (StateHead/Reverb-inspired); NOT Original ARC; single seed; 2k-step short-horizon comparison."}
        except Exception as exc:
            rec = {"study": "gated_diag_v1", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} params={rec['params']} mac={rec['mac_per_token_approx']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
