"""Token / step scaling for K2_M2_D315 (new 2k/10k best derived model).

Steps 1000, 5000, 20000 (2000 and 10000 already exist from frontier/validate
runs with the identical recipe). batch16 seq64, cosine lr3e-3->3e-4 over the
chosen total steps, EMA0.99, seed0. Derived only; NOT Original ARC.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import torch

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from fast_graph_train_v1 import train_model_fast
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
STEP_LIST = [1000, 5000, 20000]
DEFAULTS = dict(D=315, n_mats=2, inner=2, e_in=32, norm="rms", feedback=1.0,
                activation="gelu", seq=64, batch=16, lr=0.003, lr_min=0.0003,
                seed=0, ema_decay=0.99, weight_decay=0.0, clip=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    steps_list = STEP_LIST
    if args.only:
        wanted = {int(x) for x in args.only.split(",")}
        steps_list = [s for s in STEP_LIST if s in wanted]
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    for steps in steps_list:
        cfg = dict(DEFAULTS); cfg["steps"] = steps
        tag = f"scaling_tokens_v1_steps{steps}"
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("val_bpc") is not None:
                continue
        t0 = time.time(); print(f"=== tokens steps={steps} start ===", flush=True)
        try:
            torch.manual_seed(cfg["seed"])
            m = MultiMatrixStepLM(data["vocab"], D=cfg["D"], n_mats=cfg["n_mats"],
                                  inner_steps=cfg["inner"], norm=cfg["norm"],
                                  seed=cfg["seed"], feedback=cfg["feedback"],
                                  activation=cfg["activation"], e_in=cfg["e_in"]).to(device)
            actual = sum(p.numel() for p in m.parameters())
            assert actual == m.params(), (actual, m.params())
            m = train_model_fast(m, data, steps, device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=max(1000, steps // 10),
                                 weight_decay=cfg["weight_decay"],
                                 ema_decay=cfg["ema_decay"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "scaling_tokens_v1", "name": f"steps{steps}", "tag": tag,
                   **cfg, "model": "K2_M2_D315", "trainer": "cuda_graph_v1",
                   "params": m.params(), "mac_per_token_approx": m.mac_per_token(),
                   "within_target_params": True, "within_target_mac": True,
                   "tokens_processed": steps * cfg["batch"] * cfg["seq"],
                   "state_floats": cfg["D"],
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived token/step scaling for K2_M2_D315; NOT Original ARC; single seed."}
        except Exception as exc:
            rec = {"study": "scaling_tokens_v1", "name": f"steps{steps}", "tag": tag,
                   **cfg, "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== tokens steps={steps} done val={rec['val_bpc']} test={rec['test_bpc']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
