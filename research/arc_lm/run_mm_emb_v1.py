"""Embedding scale sweep on K3_M3_D240 at lr 3e-3 with EMA 0.99 (derived).

The state h is overwritten by GELU(RMSNorm(z)) each inner step (~RMS 0.5-0.6)
while the input embedding has unit std before being added to h. emb_scale
controls the relative weight of the new token versus the carried state.
All configs target-compliant.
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
    ("emb0.5", dict(emb_scale=0.5)),
    ("emb1.5", dict(emb_scale=1.5)),
    ("emb0.75", dict(emb_scale=0.75)),
    ("emb2.0", dict(emb_scale=2.0)),
    ("emb1.25", dict(emb_scale=1.25)),
]
DEFAULTS = dict(D=240, n_mats=3, inner=3, steps=2000, seq=64, batch=16, lr=0.003,
                lr_min=0.0003, seed=0, norm="rms", feedback=1.0, activation="gelu",
                clip=1.0, e=0, ema_decay=0.99, weight_decay=0.0, emb_scale=1.0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, kw in CONFIGS:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"mm_emb_v1_{name}"
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("val_bpc") is not None:
                summary.append(prev)
                continue
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            torch.manual_seed(cfg["seed"])
            m = MultiMatrixStepLM(data["vocab"], D=cfg["D"], n_mats=cfg["n_mats"],
                                  inner_steps=cfg["inner"], norm=cfg["norm"],
                                  seed=cfg["seed"], feedback=cfg["feedback"],
                                  activation=cfg["activation"], e=cfg["e"],
                                  emb_scale=cfg["emb_scale"]).to(device)
            assert sum(p.numel() for p in m.parameters()) == m.params()
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=500, weight_decay=cfg["weight_decay"],
                                 ema_decay=cfg["ema_decay"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "mm_emb_v1", "name": name, "tag": tag, **cfg,
                   "trainer": "cuda_graph_v1", "params": m.params(),
                   "mac_per_token_approx": m.mac_per_token(),
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(m.mac_per_token() <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived architecture embedding-scale sweep; NOT Original ARC; single seed; short-horizon comparison."}
        except Exception as exc:
            rec = {"study": "mm_emb_v1", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        summary.append(rec)
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)
    ok = [r for r in summary if isinstance(r.get("val_bpc"), (int, float))]
    ok.sort(key=lambda r: r["val_bpc"])
    (RESULTS / "mm_emb_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"], "mac": r["mac_per_token_approx"],
                       "wall": round(r["wall_seconds"])} for r in ok], indent=2))


if __name__ == "__main__":
    main()
