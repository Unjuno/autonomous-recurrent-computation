"""2k-step sweep of linear-attention/delta-rule matrix-state byte LM (derived)."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import torch

from linear_attn_step_lm_v1 import LinearAttnStepLM
from fast_graph_train_v1 import train_model_fast
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CONFIGS = [
    ("lin_H8_dk64_dv64_gate_norm", dict(H=8, dk=64, dv=64, out_gate=True, rms_y=True, delta=False)),
    ("lin_H4_dk112_dv112_gate_norm", dict(H=4, dk=112, dv=112, out_gate=True, rms_y=True, delta=False)),
    ("lin_H8_dk64_dv64_delta_gate_norm", dict(H=8, dk=64, dv=64, out_gate=True, rms_y=True, delta=True)),
    ("lin_H4_dk96_dv96_delta_gate_norm", dict(H=4, dk=96, dv=96, out_gate=True, rms_y=True, delta=True)),
    ("lin_H8_dk64_dv64_nogate_norm", dict(H=8, dk=64, dv=64, out_gate=False, rms_y=True, delta=False)),
    ("lin_H8_dk64_dv64_gate_norm_nodecay", dict(H=8, dk=64, dv=64, out_gate=True, rms_y=True, decay=False)),
]
DEFAULTS = dict(e_in=32, steps=2000, seq=64, batch=16, lr=0.003, lr_min=0.0003,
                seed=0, ema_decay=0.99, weight_decay=0.0)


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
        tag = f"linear_attn_v1_{name}"
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("val_bpc") is not None:
                continue
        t0 = time.time(); print(f"=== {name} start ===", flush=True)
        try:
            torch.manual_seed(cfg["seed"])
            m = LinearAttnStepLM(256, seed=cfg["seed"], **{k: cfg[k] for k in
                                ("e_in", "H", "dk", "dv", "out_gate", "rms_y", "delta", "decay") if k in cfg}).to(device)
            if "decay" not in cfg:
                m.decay = True
                m.decay_logit.requires_grad_(True)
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
            rec = {"study": "linear_attn_v1", "name": name, "tag": tag, **cfg,
                   "trainer": "cuda_graph_v1", "params": m.params(),
                   "mac_per_token_approx": m.mac_per_token(),
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(m.mac_per_token() <= 294912),
                   "state_floats": cfg["H"] * cfg["dk"] * cfg["dv"],
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived linear-attention/delta matrix-state step-LM; NOT Original ARC; single seed; 2k-step short-horizon comparison."}
        except Exception as exc:
            rec = {"study": "linear_attn_v1", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} params={rec['params']} mac={rec['mac_per_token_approx']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
