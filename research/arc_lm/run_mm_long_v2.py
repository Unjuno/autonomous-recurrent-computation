"""Long-horizon LR/shape follow-ups for multi-matrix dense step-LM (derived).

Checks whether the 2000-step LR optimum (3e-3) carries to 5k steps, and whether
the wider K3_M2_D273 config overtakes K3_M3_D240 at 5k/10k steps.
Target-compliant; single seed; CUDA-graph trainer.
"""
from __future__ import annotations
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

CONFIGS = [
    ("K3_M3_D240_lr1.5e-3_5k", dict(D=240, n_mats=3, inner=3, steps=5000, lr=0.0015, lr_min=0.00015)),
    ("K3_M3_D240_lr2e-3_5k", dict(D=240, n_mats=3, inner=3, steps=5000, lr=0.002, lr_min=0.0002)),
    ("K3_M2_D273_lr3e-3_5k", dict(D=273, n_mats=2, inner=3, steps=5000, lr=0.003, lr_min=0.0003)),
    ("K3_M2_D273_lr3e-3_10k", dict(D=273, n_mats=2, inner=3, steps=10000, lr=0.003, lr_min=0.0003)),
    ("K3_M3_D240_lr2.5e-3_5k", dict(D=240, n_mats=3, inner=3, steps=5000, lr=0.0025, lr_min=0.00025)),
]
DEFAULTS = dict(seq=64, batch=16, seed=0, norm="rms", feedback=1.0, activation="gelu",
                clip=1.0, e=0, warmup=0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, kw in CONFIGS:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"mm_long_v2_{name}"
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("val_bpc") is not None:
                print(f"=== {name} exists, skip ===", flush=True)
                summary.append(prev)
                continue
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            torch.manual_seed(cfg["seed"])
            m = MultiMatrixStepLM(data["vocab"], D=cfg["D"], n_mats=cfg["n_mats"],
                                  inner_steps=cfg["inner"], norm=cfg["norm"],
                                  seed=cfg["seed"], feedback=cfg["feedback"],
                                  activation=cfg["activation"], e=cfg["e"]).to(device)
            actual = sum(p.numel() for p in m.parameters())
            assert actual == m.params(), (actual, m.params())
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=1000, warmup=cfg["warmup"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            mac = m.mac_per_token()
            rec = {"study": "mm_long_v2", "name": name, "tag": tag, **cfg,
                   "trainer": "cuda_graph_v1",
                   "params": m.params(), "mac_per_token_approx": mac,
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(mac <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived architecture long-horizon LR/shape follow-up (cycled independent dense transitions); NOT Original ARC; single seed."}
        except Exception as exc:
            rec = {"study": "mm_long_v2", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        summary.append(rec)
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} "
              f"params={rec['params']} mac={rec['mac_per_token_approx']} err={rec['error']} "
              f"wall={rec['wall_seconds']:.0f}s ===", flush=True)
    ok = [r for r in summary if isinstance(r.get("val_bpc"), (int, float))]
    ok.sort(key=lambda r: r["val_bpc"])
    (RESULTS / "mm_long_v2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "steps": r["steps"], "val_bpc": r["val_bpc"],
                       "test_bpc": r["test_bpc"], "params": r["params"],
                       "mac": r["mac_per_token_approx"],
                       "within": r.get("within_target_params") and r.get("within_target_mac"),
                       "wall": round(r["wall_seconds"])} for r in ok], indent=2))


if __name__ == "__main__":
    main()
