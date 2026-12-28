"""Architecture micro-sweep v2 at lr3e-3 + EMA0.99 (derived, CUDA graph).

Input bottleneck (e_in) frees embedding params to widen D (257/266/248),
plus transition bias (z_bias), post-norm bias (post_bias), and per-inner-step
RMSNorm gamma (step_gamma). All target-compliant.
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
    ("in64_D257", dict(D=257, n_mats=3, inner=3, e_in=64)),
    ("in32_D266", dict(D=266, n_mats=3, inner=3, e_in=32)),
    ("in96_D248", dict(D=248, n_mats=3, inner=3, e_in=96)),
    ("z_bias", dict(D=240, n_mats=3, inner=3, z_bias=True)),
    ("post_bias", dict(D=240, n_mats=3, inner=3, post_bias=True)),
    ("step_gamma", dict(D=240, n_mats=3, inner=3, step_gamma=True)),
]
DEFAULTS = dict(steps=2000, seq=64, batch=16, lr=0.003, lr_min=0.0003, seed=0,
                norm="rms", feedback=1.0, activation="gelu", clip=1.0, e=0,
                ema_decay=0.99, weight_decay=0.0, e_in=0, z_bias=False,
                post_bias=False, step_gamma=False, residual_mix=0.0, w_init="orth")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, kw in CONFIGS:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"mm_arch_v2_{name}"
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
                                  e_in=cfg["e_in"], z_bias=cfg["z_bias"],
                                  post_bias=cfg["post_bias"],
                                  step_gamma=cfg["step_gamma"],
                                  residual_mix=cfg["residual_mix"],
                                  w_init=cfg["w_init"]).to(device)
            actual = sum(p.numel() for p in m.parameters())
            assert actual == m.params(), (actual, m.params())
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=500, weight_decay=cfg["weight_decay"],
                                 ema_decay=cfg["ema_decay"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "mm_arch_v2", "name": name, "tag": tag, **cfg,
                   "trainer": "cuda_graph_v1", "params": m.params(),
                   "mac_per_token_approx": m.mac_per_token(),
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(m.mac_per_token() <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived architecture micro-sweep (input bottleneck/bias/step_gamma); NOT Original ARC; single seed; short-horizon comparison."}
        except Exception as exc:
            rec = {"study": "mm_arch_v2", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        summary.append(rec)
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} params={rec['params']} mac={rec['mac_per_token_approx']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)
    ok = [r for r in summary if isinstance(r.get("val_bpc"), (int, float))]
    ok.sort(key=lambda r: r["val_bpc"])
    (RESULTS / "mm_arch_v2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"], "mac": r["mac_per_token_approx"]} for r in ok], indent=2))


if __name__ == "__main__":
    main()
