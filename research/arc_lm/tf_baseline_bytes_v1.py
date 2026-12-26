"""Byte-level (vocab 256) Transformer baseline for comparison with byte-level step-LM."""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arc_lm_v1
from arc_lm_v1 import TFTeacher, batched, bpc, evaluate  # noqa: E402
from arc_step_lm_bytes_v1 import load_bytes  # noqa: E402

RESULTS = HERE / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.0003)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--data", default="enwik8_20m.txt")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / args.data)
    torch.manual_seed(args.seed)
    model = TFTeacher(data["vocab"], d=args.d, heads=args.heads, layers=args.layers,
                      ff=args.ff, ctx=args.seq).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = torch.Generator().manual_seed(args.seed + 1)
    t0 = time.time()
    for step in range(args.steps):
        x, y = batched(data["train"], args.batch, args.seq, rng, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 1000 == 0 or step == 0:
            print(f"TF-bytes d{args.d} L{args.layers} step {step+1}/{args.steps} ce {float(loss):.4f}", flush=True)
    va = evaluate(model, data["val"], args.batch, args.seq, device)
    te = evaluate(model, data["test"], args.batch, args.seq, device)
    tag = args.tag or f"tf_bytes_d{args.d}_L{args.layers}_ff{args.ff}_{args.steps}_s{args.seed}"
    rec = {"study": "tf_baseline_bytes_v1", "tag": tag, "vocab": 256, "data": args.data,
           "params": model.params(), "d": args.d, "heads": args.heads, "layers": args.layers,
           "ff": args.ff, "ctx": args.seq, "batch": args.batch, "steps": args.steps, "lr": args.lr,
           "seed": args.seed, "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
           "wall_seconds": time.time() - t0, "device": str(device),
           "limits": "Derived byte-level Transformer baseline (vocab256, bpc=bits/byte); same byte split/batch as byte-level step-LM; one seed."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
