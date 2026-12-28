"""One-side full I/O (full embedding + bottleneck head) with inner2 dense transition.

Rationale: full embedding lookup costs 0 MAC, bottleneck head is light in MAC
(e*(D+256)), so wider D than the D325 full-IO inner2 cap fits both budgets when
inner=2. Sweep D/e along the MAC frontier + head nonlinearity (zero extra
params/MAC) and head init matching. Derived architecture; NOT Original ARC.
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import torch

from dense_io_step_lm_v1 import DenseIOStepLM
from fast_graph_train_v1 import train_model_fast
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CONFIGS = [
    ("D340_in2_inputfull_e106_rms", dict(D=340, e=106, inner=2, io_mode="input_full", norm="rms")),
    ("D340_in2_inputfull_e106_headnonlin", dict(D=340, e=106, inner=2, io_mode="input_full", norm="rms", head_nonlin=True)),
    ("D344_in2_inputfull_e97_rms", dict(D=344, e=97, inner=2, io_mode="input_full", norm="rms")),
    ("D336_in2_inputfull_e116_rms", dict(D=336, e=116, inner=2, io_mode="input_full", norm="rms")),
    ("D330_in2_inputfull_e131_rms", dict(D=330, e=131, inner=2, io_mode="input_full", norm="rms")),
    ("D344_in2_inputfull_e97_headnonlin", dict(D=344, e=97, inner=2, io_mode="input_full", norm="rms", head_nonlin=True)),
    ("D340_in2_inputfull_e106_headinitmatch", dict(D=340, e=106, inner=2, io_mode="input_full", norm="rms", head_init_match=True)),
    ("D340_in2_inputfull_e106_headnonlin_match", dict(D=340, e=106, inner=2, io_mode="input_full", norm="rms", head_nonlin=True, head_init_match=True)),
]
DEFAULTS = dict(steps=2000, seq=64, batch=16, lr=0.0005, lr_min=0.00005, seed=0,
                feedback=1.0, activation="gelu", clip=1.0, norm="rms",
                head_nonlin=False, input_nonlin=False, head_init_match=False)


def main():
    # preflight budget report
    for name, kw in CONFIGS:
        m = DenseIOStepLM(256, D=kw["D"], e=kw["e"], inner_steps=kw["inner"],
                          io_mode=kw["io_mode"], norm=kw["norm"], seed=0,
                          head_nonlin=kw.get("head_nonlin", False),
                          input_nonlin=kw.get("input_nonlin", False),
                          head_init_match=kw.get("head_init_match", False))
        print(f"preflight {name}: params={m.params()} mac={m.mac_per_token()} "
              f"within={m.params() <= 298368 and m.mac_per_token() <= 294912}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    summary = []
    for name, kw in CONFIGS:
        cfg = dict(DEFAULTS)
        cfg.update(kw)
        tag = f"oneside_inner2_v1_{name}"
        t0 = time.time()
        print(f"=== {name} start ===", flush=True)
        try:
            torch.manual_seed(cfg["seed"])
            m = DenseIOStepLM(256, D=cfg["D"], e=cfg["e"], inner_steps=cfg["inner"],
                              io_mode=cfg["io_mode"], norm=cfg["norm"], seed=cfg["seed"],
                              feedback=cfg["feedback"], activation=cfg["activation"],
                              head_nonlin=cfg["head_nonlin"], input_nonlin=cfg["input_nonlin"],
                              head_init_match=cfg["head_init_match"]).to(device)
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=500)
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            mac = m.mac_per_token()
            rec = {"study": "oneside_inner2_v1", "name": name, "tag": tag, **cfg,
                   "trainer": "cuda_graph_v1",
                   "params": m.params(), "mac_per_token_approx": mac,
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(mac <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived architecture (dense inner2 transition, full embedding + bottleneck head); NOT Original ARC; single seed; short-horizon comparison."}
        except Exception as exc:
            rec = {"study": "oneside_inner2_v1", "name": name, "tag": tag, **cfg,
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
    (RESULTS / "oneside_inner2_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{"name": r["name"], "val_bpc": r["val_bpc"], "test_bpc": r["test_bpc"],
                       "params": r["params"], "mac": r["mac_per_token_approx"],
                       "within": r.get("within_target_params") and r.get("within_target_mac"),
                       "wall": round(r["wall_seconds"])} for r in ok], indent=2))


if __name__ == "__main__":
    main()
