"""High-LR frontier on multi-matrix dense step-LM (derived, CUDA-graph trainer).

lr 2e-3 gave val 2.5296 / test 2.4069 on K3_M3_D240 (lr 5e-4: 2.7244).
Sweeps higher LR (2.5e-3, 3e-3, 4e-3), lr floor, warmup, depth (K4 full / K4
bottleneck D256), and reduced-diversity K3_M2_D273 at lr 2e-3.
All configs target-compliant under both budgets.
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
    ("K3_M3_D240_lr2.5e-3", dict(D=240, n_mats=3, inner=3, lr=0.0025, lr_min=0.00025)),
    ("K3_M3_D240_lr3e-3", dict(D=240, n_mats=3, inner=3, lr=0.003, lr_min=0.0003)),
    ("K4_M3_D240_lr2e-3", dict(D=240, n_mats=3, inner=4, lr=0.002, lr_min=0.0002)),
    ("K3_M2_D273_lr2e-3", dict(D=273, n_mats=2, inner=3, lr=0.002, lr_min=0.0002)),
    ("K3_M3_D240_lr2e-3_min4e-4", dict(D=240, n_mats=3, inner=3, lr=0.002, lr_min=0.0004)),
    ("K3_M3_D240_lr2e-3_warmup100", dict(D=240, n_mats=3, inner=3, lr=0.002, lr_min=0.0002, warmup=100)),
    ("K4_M3_D256_e64_lr2e-3", dict(D=256, n_mats=3, inner=4, lr=0.002, lr_min=0.0002, e=64)),
    ("K3_M3_D240_lr4e-3", dict(D=240, n_mats=3, inner=3, lr=0.004, lr_min=0.0004)),
    ("K3_M3_D240_lr2e-3_clip2", dict(D=240, n_mats=3, inner=3, lr=0.002, lr_min=0.0002, clip=2.0)),
]
DEFAULTS = dict(steps=2000, seq=64, batch=16, seed=0, norm="rms",
                feedback=1.0, activation="gelu", clip=1.0, e=0, warmup=0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, kw in CONFIGS:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"mm_lr_v3_{name}"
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
                                 log_every=500, warmup=cfg["warmup"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            mac = m.mac_per_token()
            rec = {"study": "mm_lr_v3", "name": name, "tag": tag, **cfg,
                   "trainer": "cuda_graph_v1",
                   "params": m.params(), "mac_per_token_approx": mac,
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(mac <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived architecture (cycled independent dense transitions, full I/O unless e>0 bottleneck head); NOT Original ARC; single seed; short-horizon comparison."}
        except Exception as exc:
            rec = {"study": "mm_lr_v3", "name": name, "tag": tag, **cfg,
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
    (RESULTS / "mm_lr_v3_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"], "mac": r["mac_per_token_approx"],
                       "within": r.get("within_target_params") and r.get("within_target_mac"),
                       "wall": round(r["wall_seconds"])} for r in ok], indent=2))


if __name__ == "__main__":
    main()
