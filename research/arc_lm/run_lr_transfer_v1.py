"""LR-transfer references + multi-matrix shape/regularization at lr 1e-3.

Since lr 1e-3 gave a large gain on multi-matrix models, re-baseline reference
architectures (single-matrix RMS D320, one-side D336, both-bottleneck D288) at
the new LR, and probe clip / lr_min / K2 shapes + paired-matrix variants.
All target-compliant; derived architectures; CUDA-graph trainer.
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import torch

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from dense_io_step_lm_v1 import DenseIOStepLM
from fast_graph_train_v1 import train_model_fast
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
VOCAB = 256

CONFIGS = [
    ("Ref_D320_in1_full_rms_lr1e-3",
     dict(kind="dense_io", D=320, e=0, inner=1, io_mode="full", lr=0.001, lr_min=0.0001)),
    ("Ref_oneside_D336_in2_e116_lr1e-3",
     dict(kind="dense_io", D=336, e=116, inner=2, io_mode="input_full", lr=0.001, lr_min=0.0001)),
    ("Ref_both_D288_in2_e155_lr1e-3",
     dict(kind="dense_io", D=288, e=155, inner=2, io_mode="both", lr=0.001, lr_min=0.0001)),
    ("mm_K3_M3_D240_clip2_lr1e-3",
     dict(kind="mm", D=240, n_mats=3, inner=3, lr=0.001, lr_min=0.0001, clip=2.0)),
    ("mm_K3_M3_D240_min2e-4_lr1e-3",
     dict(kind="mm", D=240, n_mats=3, inner=3, lr=0.001, lr_min=0.0002)),
    ("mm_K2_M2_D278_lr1e-3",
     dict(kind="mm", D=278, n_mats=2, inner=2, lr=0.001, lr_min=0.0001)),
    ("mm_K2_M1_D325_lr1e-3",
     dict(kind="mm", D=325, n_mats=1, inner=2, lr=0.001, lr_min=0.0001)),
    ("mm_K4_M2_D241_lr1e-3",
     dict(kind="mm", D=241, n_mats=2, inner=4, lr=0.001, lr_min=0.0001)),
]
DEFAULTS = dict(steps=2000, seq=64, batch=16, seed=0, norm="rms",
                feedback=1.0, activation="gelu", clip=1.0)


def make_model(cfg, vocab, device):
    torch.manual_seed(cfg["seed"])
    if cfg["kind"] == "mm":
        m = MultiMatrixStepLM(vocab, D=cfg["D"], n_mats=cfg["n_mats"],
                              inner_steps=cfg["inner"], norm=cfg["norm"],
                              seed=cfg["seed"], feedback=cfg["feedback"],
                              activation=cfg["activation"]).to(device)
        params, mac = m.params(), m.mac_per_token()
        arch = {k: cfg[k] for k in ("D", "n_mats", "inner")}
        arch["architecture"] = "multi_matrix"
    else:
        m = DenseIOStepLM(vocab, D=cfg["D"], e=cfg["e"], inner_steps=cfg["inner"],
                          io_mode=cfg["io_mode"], norm=cfg["norm"], seed=cfg["seed"],
                          feedback=cfg["feedback"], activation=cfg["activation"]).to(device)
        params, mac = m.params(), m.mac_per_token()
        arch = {k: cfg[k] for k in ("D", "e", "inner", "io_mode")}
        arch["architecture"] = "dense_io"
    return m, params, mac, arch


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, kw in CONFIGS:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"lr_transfer_v1_{name}"
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            m, params, mac, arch = make_model(cfg, data["vocab"], device)
            actual = sum(p.numel() for p in m.parameters())
            assert actual == params, (actual, params)
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=500)
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "lr_transfer_v1", "name": name, "tag": tag,
                   "kind": cfg["kind"], "activation": cfg["activation"],
                   "feedback": cfg["feedback"], "norm": cfg["norm"],
                   "steps": cfg["steps"], "seq": cfg["seq"], "batch": cfg["batch"],
                   "lr": cfg["lr"], "lr_min": cfg["lr_min"], "clip": cfg["clip"],
                   "seed": cfg["seed"], **arch, "trainer": "cuda_graph_v1",
                   "params": params, "mac_per_token_approx": mac,
                   "within_target_params": bool(params <= 298368),
                   "within_target_mac": bool(mac <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived architecture; NOT Original ARC; single seed; short-horizon comparison."}
        except Exception as exc:
            rec = {"study": "lr_transfer_v1", "name": name, "tag": tag,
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
    (RESULTS / "lr_transfer_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"], "mac": r["mac_per_token_approx"],
                       "within": r.get("within_target_params") and r.get("within_target_mac"),
                       "wall": round(r["wall_seconds"])} for r in ok], indent=2))


if __name__ == "__main__":
    main()
