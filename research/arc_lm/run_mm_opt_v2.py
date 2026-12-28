"""Second-wave multi-matrix controls at lr 3e-3 (derived, CUDA-graph trainer).

Tests decoupled weight decay (AdamW-style), EMA weights, IO tying at wider D273
with 3 independent matrices (same MAC as M2 D273), 4-matrix depth4 D216, and
feedback off. All configs target-compliant (params<=298368, MAC<=294912).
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
    ("d240_wd0.01", dict(D=240, n_mats=3, inner=3, weight_decay=0.01)),
    ("d240_wd0.1", dict(D=240, n_mats=3, inner=3, weight_decay=0.1)),
    ("d240_ema0.99", dict(D=240, n_mats=3, inner=3, ema_decay=0.99)),
    ("d240_ema0.995", dict(D=240, n_mats=3, inner=3, ema_decay=0.995)),
    ("tie_io_M3_D273", dict(D=273, n_mats=3, inner=3, tie_io=True)),
    ("K4_M4_D216", dict(D=216, n_mats=4, inner=4)),
    ("feedback0", dict(D=240, n_mats=3, inner=3, feedback=0.0)),
]
DEFAULTS = dict(steps=2000, seq=64, batch=16, lr=0.003, lr_min=0.0003, seed=0,
                norm="rms", feedback=1.0, activation="gelu", clip=1.0, e=0,
                warmup=0, residual=False, tie_io=False, weight_decay=0.0, ema_decay=0.0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, kw in CONFIGS:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"mm_opt_v2_{name}"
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
                                  activation=cfg["activation"], e=cfg["e"],
                                  residual=cfg["residual"], tie_io=cfg["tie_io"]).to(device)
            actual = sum(p.numel() for p in m.parameters())
            assert actual == m.params(), (actual, m.params())
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=500, warmup=cfg["warmup"],
                                 weight_decay=cfg["weight_decay"],
                                 ema_decay=cfg["ema_decay"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            mac = m.mac_per_token()
            rec = {"study": "mm_opt_v2", "name": name, "tag": tag, **cfg,
                   "trainer": "cuda_graph_v1",
                   "params": m.params(), "mac_per_token_approx": mac,
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(mac <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived architecture control/optimizer sweep (cycled independent dense transitions); NOT Original ARC; single seed; short-horizon comparison."}
        except Exception as exc:
            rec = {"study": "mm_opt_v2", "name": name, "tag": tag, **cfg,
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
    (RESULTS / "mm_opt_v2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"], "mac": r["mac_per_token_approx"],
                       "within": r.get("within_target_params") and r.get("within_target_mac"),
                       "wall": round(r["wall_seconds"])} for r in ok], indent=2))


if __name__ == "__main__":
    main()
