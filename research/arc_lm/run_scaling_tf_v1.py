"""Transformer baseline scaling family for comparison with K2 width scaling.

TFTeacher L=2, heads=4, ff=2*d, ctx=64, vocab=256, batch16 seq64, AdamW
lr1e-3 constant, weight_decay0.01, clip1.0, 2000 steps, seed0 (same protocol as
the existing TF bytes baseline files). Derived baseline only; NOT Original ARC.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import torch
import torch.nn.functional as F

from arc_lm_v1 import TFTeacher, batched, bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
D_LIST = [48, 64, 96, 128, 192, 256, 384]


def tf_mac(d, layers, ff, ctx=64, vocab=256):
    per_layer = 4 * d * d + 2 * ctx * d + 2 * d * ff
    return layers * per_layer + d * vocab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    ds = D_LIST
    if args.only:
        wanted = {int(x) for x in args.only.split(",")}
        ds = [d for d in D_LIST if d in wanted]
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    batch, seq, steps = 16, 64, 2000
    for d in ds:
        name = f"d{d}"
        tag = f"scaling_tf_v1_{name}"
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("val_bpc") is not None:
                continue
        t0 = time.time(); print(f"=== TF d={d} start ===", flush=True)
        try:
            torch.manual_seed(0)
            m = TFTeacher(256, d=d, heads=4, layers=2, ff=2 * d, ctx=seq).to(device)
            params = m.params()
            mac = tf_mac(d, 2, 2 * d, seq)
            opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.01)
            rng = torch.Generator().manual_seed(1)
            for step in range(steps):
                x, y = batched(data["train"], batch, seq, rng, device)
                loss = F.cross_entropy(m(x).reshape(-1, 256), y.reshape(-1))
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                if (step + 1) % 500 == 0 or step == 0:
                    print(f"step {step+1}/{steps} ce {float(loss):.4f}", flush=True)
            va = evaluate(m, data["val"], batch, seq, device)
            te = evaluate(m, data["test"], batch, seq, device)
            rec = {"study": "scaling_tf_v1", "name": name, "tag": tag,
                   "d": d, "heads": 4, "layers": 2, "ff": 2 * d, "ctx": seq,
                   "steps": steps, "batch": batch, "seq": seq, "seed": 0,
                   "params": params, "mac_per_token_approx": mac,
                   "within_target_params": bool(params <= 298368),
                   "within_target_mac": bool(mac <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Transformer scaling reference family (L2, ff=2d, ctx64, AdamW lr1e-3 const); derived baseline; single seed; 2k steps; NOT Original ARC."}
        except Exception as exc:
            rec = {"study": "scaling_tf_v1", "name": name, "tag": tag,
                   "d": d, "heads": 4, "layers": 2, "ff": 2 * d, "ctx": seq,
                   "steps": steps, "batch": batch, "seq": seq, "seed": 0,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== TF d={d} done val={rec['val_bpc']} test={rec['test_bpc']} params={rec['params']} mac={rec['mac_per_token_approx']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
