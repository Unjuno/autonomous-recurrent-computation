"""TF reference with cosine lr + EMA (fairer schedule vs our cosine+EMA recipe).

TFTeacher L2, heads4, ff=2d, ctx64, batch16 seq64, 2k steps, seed0,
AdamW lr 3e-3 -> 3e-4 cosine, weight_decay0.01, clip1.0, EMA0.99.
Derived baseline only; NOT Original ARC.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import time
from pathlib import Path
import torch
import torch.nn.functional as F

from arc_lm_v1 import TFTeacher, batched, bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
D_LIST = [96, 192, 384]


def tf_mac(d, layers, ff, ctx=64, vocab=256):
    return layers * (4 * d * d + 2 * ctx * d + 2 * d * ff) + d * vocab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--lr", type=float, default=0.003)
    args = ap.parse_args()
    ds = D_LIST
    if args.only:
        wanted = {int(x) for x in args.only.split(",")}
        ds = [d for d in D_LIST if d in wanted]
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    batch, seq, steps = 16, 64, 2000
    lr_hi = float(args.lr)
    for d in ds:
        tag = (f"scaling_tf_tuned_v1_d{d}" if abs(lr_hi - 0.003) < 1e-12
               else f"scaling_tf_tuned_v1_d{d}_lr{lr_hi:g}")
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("val_bpc") is not None:
                continue
        t0 = time.time(); print(f"=== TF tuned d={d} start ===", flush=True)
        try:
            torch.manual_seed(0)
            m = TFTeacher(256, d=d, heads=4, layers=2, ff=2 * d, ctx=seq).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=lr_hi, weight_decay=0.01)
            ema = copy.deepcopy([p.detach() for p in m.parameters()])
            params = [p for p in m.parameters()]
            rng = torch.Generator().manual_seed(1)
            lr_lo = lr_hi / 10.0
            for step in range(steps):
                frac = step / max(1, steps - 1)
                cur = lr_lo + (lr_hi - lr_lo) * 0.5 * (1.0 + math.cos(math.pi * frac))
                for g in opt.param_groups:
                    g["lr"] = cur
                x, y = batched(data["train"], batch, seq, rng, device)
                loss = F.cross_entropy(m(x).reshape(-1, 256), y.reshape(-1))
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                with torch.no_grad():
                    for e, p in zip(ema, params):
                        e.mul_(0.99).add_(p, alpha=0.01)
                if (step + 1) % 500 == 0 or step == 0:
                    print(f"step {step+1}/{steps} ce {float(loss):.4f} lr {cur:.2g}", flush=True)
            with torch.no_grad():
                for p, e in zip(params, ema):
                    p.copy_(e)
            va = evaluate(m, data["val"], batch, seq, device)
            te = evaluate(m, data["test"], batch, seq, device)
            rec = {"study": "scaling_tf_tuned_v1", "name": f"d{d}", "tag": tag,
                   "d": d, "heads": 4, "layers": 2, "ff": 2 * d, "ctx": seq,
                   "steps": steps, "batch": batch, "seq": seq, "seed": 0,
                   "lr": lr_hi, "lr_min": lr_lo, "ema_decay": 0.99,
                   "params": m.params(), "mac_per_token_approx": tf_mac(d, 2, 2 * d, seq),
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(tf_mac(d, 2, 2 * d, seq) <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Transformer reference with cosine lr + EMA schedule; derived baseline; single seed; 2k steps; NOT Original ARC."}
        except Exception as exc:
            rec = {"study": "scaling_tf_tuned_v1", "name": f"d{d}", "tag": tag,
                   "d": d, "steps": steps, "params": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== TF tuned d={d} done val={rec['val_bpc']} test={rec['test_bpc']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
