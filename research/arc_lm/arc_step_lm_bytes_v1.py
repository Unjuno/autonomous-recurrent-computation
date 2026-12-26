"""Byte-level step-loop LM runner: standard enwik8 byte vocabulary (256).

Uses raw bytes of the corpus instead of UTF-8 decoded characters, reducing embedding
and head parameters/MACs dramatically and making bpc directly bits-per-byte.
Same ARCStepLM architecture and train/evaluate routines as arc_step_lm_v1.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arc_lm_v1
from arc_lm_v1 import batched, bpc, evaluate  # noqa: E402
from arc_step_lm_v1 import train, RESULTS  # noqa: E402


def load_bytes(data_path):
    raw = data_path.read_bytes()
    ids = torch.tensor(list(raw), dtype=torch.long)
    n = len(ids)
    n_test = int(n * 0.05); n_val = int(n * 0.05)
    return {"train": ids[: n - n_val - n_test],
            "val": ids[n - n_val - n_test: n - n_test],
            "test": ids[n - n_test:], "vocab": 256}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=2048)
    ap.add_argument("--inner", type=int, default=2)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--feedback", type=float, default=1.0)
    ap.add_argument("--tie", action="store_true")
    ap.add_argument("--data", default="enwik8_20m.txt")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    t_load = time.time()
    data = load_bytes(HERE / "data" / args.data)
    load_s = time.time() - t_load
    t0 = time.time()
    model = train(data, args.steps, device, args.width, args.inner, args.lr,
                  args.batch, args.seq, args.seed, args.feedback, tie=args.tie)
    va = evaluate(model, data["val"], args.batch, args.seq, device)
    te = evaluate(model, data["test"], args.batch, args.seq, device)
    tag = args.tag or f"stepLM_bytes_w{args.width}_in{args.inner}_{args.steps}_s{args.seed}"
    rec = {"study": "arc_step_lm_bytes_v1", "tag": tag, "vocab": 256, "data": args.data,
           "width": args.width, "inner_steps": args.inner, "steps": args.steps,
           "seq": args.seq, "lr": args.lr, "seed": args.seed, "tie": bool(args.tie),
           "params": model.params(), "val_ce": va, "val_bpc": bpc(va),
           "test_ce": te, "test_bpc": bpc(te),
           "wall_seconds": time.time() - t0, "data_load_seconds": load_s,
           "device": str(device),
           "limits": "Derived architecture (learnable embedding/decoder; output feedback); byte-level vocab256 so bpc is bits per byte; single seed/width; not Original ARC, not a frontier claim."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
