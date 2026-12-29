"""2k sweep of Wave 29 extra architecture levers on the K2 frontend/topology.

All configs keep params<=298,368 and MAC/token<=294,912 (checked); derived
architecture only; NOT Original ARC; single seed, 2k steps.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import torch

from mm_extra_step_lm_v1 import ExtraMMStepLM
from fast_graph_train_v1 import train_model_fast
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CONFIGS = [
    ("tanh_act", dict(activation="tanh")),
    ("sym_W", dict(w_mode="sym")),
    ("skew_W", dict(w_mode="skew")),
    ("row_norm_W", dict(w_mode="row_norm")),
    ("circulant_W", dict(w_mode="circulant")),
    ("learned_fb", dict(fb_mode="learned")),
    ("conv4", dict(conv_k=4)),
    ("conv8", dict(conv_k=8)),
    ("dense_D305", dict(D=305)),
    ("cond_r8_D305", dict(D=305, cond_r=8)),
    ("cond_r6_D315_e24", dict(D=315, e_in=24, cond_r=6)),
]
DEFAULTS = dict(D=315, n_mats=2, inner=2, e_in=32, feedback=1.0,
                activation="gelu", w_mode="free", fb_mode="fixed", conv_k=0,
                cond_r=0, steps=2000, seq=64, batch=16, lr=0.003, lr_min=0.0003,
                seed=0, ema_decay=0.99, weight_decay=0.0, clip=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    cfgs = CONFIGS
    if args.only:
        wanted = set(args.only.split(","))
        cfgs = [c for c in CONFIGS if c[0] in wanted]
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    for name, kw in cfgs:
        cfg = dict(DEFAULTS); cfg.update(kw)
        tag = f"mm_extra_v1_{name}"
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("val_bpc") is not None:
                continue
        t0 = time.time(); print(f"=== {name} start ===", flush=True)
        try:
            torch.manual_seed(cfg["seed"])
            m = ExtraMMStepLM(data["vocab"], D=cfg["D"], n_mats=cfg["n_mats"],
                              inner_steps=cfg["inner"], e_in=cfg["e_in"],
                              feedback=cfg["feedback"], activation=cfg["activation"],
                              w_mode=cfg["w_mode"], fb_mode=cfg["fb_mode"],
                              conv_k=cfg["conv_k"], cond_r=cfg["cond_r"],
                              seed=cfg["seed"]).to(device)
            actual = sum(p.numel() for p in m.parameters())
            assert actual == m.params(), (actual, m.params())
            assert m.params() <= 298368 and m.mac_per_token() <= 294912, (m.params(), m.mac_per_token())
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=500, weight_decay=cfg["weight_decay"],
                                 ema_decay=cfg["ema_decay"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "mm_extra_v1", "name": name, "tag": tag, **cfg,
                   "trainer": "cuda_graph_v1", "params": m.params(),
                   "mac_per_token_approx": m.mac_per_token(),
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(m.mac_per_token() <= 294912),
                   "state_floats": cfg["D"],
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived extended architecture lever sweep; NOT Original ARC; single seed; 2k steps."}
        except Exception as exc:
            rec = {"study": "mm_extra_v1", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} params={rec['params']} mac={rec['mac_per_token_approx']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
