"""Low-data efficiency test: train best derived recurrent model or TF baseline on a
small slice of the 20MB enwik8 training split, evaluate on the full held-out val/test.

Usage: python run_data_efficiency_v1.py --model mm|tf --subset 1000000 --steps 5000
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import torch
import torch.nn.functional as F

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from fast_graph_train_v1 import train_model_fast
from arc_lm_v1 import batched, bpc, evaluate, TFTeacher
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mm", "tf"], required=True)
    ap.add_argument("--subset", type=int, default=1_000_000)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    train_sub = data["train"][: args.subset]
    data_sub = dict(data)
    data_sub["train"] = train_sub
    tag = f"data_eff_v1_{args.model}_sub{args.subset}_st{args.steps}_s{args.seed}"
    out = RESULTS / f"{tag}.json"
    t0 = time.time()
    if args.model == "mm":
        torch.manual_seed(args.seed)
        m = MultiMatrixStepLM(data["vocab"], D=266, n_mats=3, inner_steps=3,
                              norm="rms", seed=args.seed, e_in=32).to(device)
        assert sum(p.numel() for p in m.parameters()) == m.params()
        m = train_model_fast(m, data_sub, args.steps, device, lr=0.003, lr_min=0.0003,
                             batch=16, seq=64, seed=args.seed, clip=1.0, verbose=True,
                             log_every=1000, ema_decay=0.99)
        params, mac = m.params(), m.mac_per_token()
        extra = {"lr": 0.003, "lr_min": 0.0003, "ema_decay": 0.99,
                 "batch": 16, "seq": 64, "optimizer": "Adam"}
    else:
        torch.manual_seed(args.seed)
        model = TFTeacher(data["vocab"], d=384, heads=6, layers=2, ff=1024, ctx=64).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        rng = torch.Generator().manual_seed(args.seed + 1)
        for step in range(args.steps):
            x, y = batched(train_sub, 16, 64, rng, device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if (step + 1) % 1000 == 0 or step == 0:
                print(f"tf step {step+1}/{args.steps} ce {float(loss):.4f}", flush=True)
        m = model
        params, mac = m.params(), 2949120
        extra = {"lr": 0.001, "batch": 16, "seq": 64, "optimizer": "AdamW wd0.01 const-lr"}
    va = evaluate(m, data["val"], 16, 64, device)
    te = evaluate(m, data["test"], 16, 64, device)
    rec = {"study": "data_efficiency_v1", "model": args.model,
           "subset_bytes": args.subset, "train_tokens_seen": args.subset,
           "steps": args.steps, "tokens_processed": args.steps * 16 * 64,
           "seed": args.seed, **extra, "params": params,
           "mac_per_token_approx": mac,
           "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
           "wall_seconds": time.time() - t0, "device": str(device),
           "limits": "Derived vs TF baseline on reduced 20MB enwik8 train slice; single seed; "
                     "not equal-quality efficiency proof."}
    out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"=== {tag} val={rec['val_bpc']:.4f} test={rec['test_bpc']:.4f} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
