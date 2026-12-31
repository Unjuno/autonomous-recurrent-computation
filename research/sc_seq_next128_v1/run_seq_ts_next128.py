"""Scale separate ingestion/autonomous W to width1024-class on fresh next128 20MiB full epoch.

Reuses fresh next12820MiB split/data (20,971,520 windows, batch4096x5120 full
epoch; val/test eval8192; vocab16 context8 simplex15 output15 bits prep4
horizon19). Derived sequential fixed-W/phi/B interface: prestate ingestion of
8 token 4-bit codes via fixed B[N,4], then prep4+15 readout autonomous steps
(27 transitions). Variants:
- seq_sep_w724: width724, params2*724^2=1,048,352 ~ packed/TF1024 params
  1,048,576/1,048,112; MAC221? -> compute14,175,920 =0.7115x packed ARC1024
  MAC19,922,944. Compared vs existing next128 seed0,1 packed ARC1024 and
  matched/strong TF baselines.
- seq_sep_w1024: width1024, params2,097,152 (2x), MAC28,344,320=1.423x packed.
No test-set selection; fixed lr1e-3->1e-4 AdamW wd0.01.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research" / "arc_tinystories_next128_v1"))
sys.path.insert(0, str(ROOT / "research" / "arc_tinystories_prefix128_v1"))
from tinystories_data_next128 import CTX, VOCAB, codebook, full_epoch_batches, get_data  # noqa: E402
from arc_core_torch_fast import _PhiFn  # noqa: E402

torch.set_num_threads(1)
SQRT2 = math.sqrt(2.0)
HORIZON_PACKED = 19
PREP = 4
OUT_BITS = 15
SEQ_TOTAL = CTX + PREP + OUT_BITS  # 27
READ_TIMES = list(range(CTX + PREP, SEQ_TOTAL))
SIGMA2 = 0.125 * OUT_BITS * 0.5


def fast_phi(z):
    return _PhiFn.apply(z)


def token_bits(x_ids):
    sh = torch.arange(4, device=x_ids.device, dtype=torch.long)
    return 2.0 * (((x_ids.long().unsqueeze(-1) >> sh) & 1).float()) - 1.0


class PackedTS(nn.Module):
    def __init__(self, width, init_seed, device):
        super().__init__()
        self.N = width
        g = torch.Generator(device="cpu")
        g.manual_seed(int(init_seed))
        self.W = nn.Parameter(torch.randn(width, width, generator=g) / math.sqrt(width))
        self.to(device)

    def forward(self, x_ids):
        bits = token_bits(x_ids)  # B,8,4
        x = torch.zeros(len(x_ids), self.N, device=x_ids.device)
        x[:, :32] = bits.reshape(len(x_ids), 32)
        h = x
        outs = []
        for t in range(HORIZON_PACKED):
            h = fast_phi(h @ self.W.T)
            if t >= PREP:
                outs.append((h[:, 12] - h[:, 13]) / SQRT2)
        return torch.stack(outs, dim=1)


class SeqTS(nn.Module):
    def __init__(self, width, separate, init_seed, device, init="normal"):
        super().__init__()
        self.N = width
        self.separate = bool(separate)
        self.init = init
        g = torch.Generator(device="cpu")
        g.manual_seed(int(init_seed))

        def make_w():
            if init == "orth":
                q, _ = torch.linalg.qr(torch.randn(width, width, generator=g))
                return q
            if init == "normal":
                return torch.randn(width, width, generator=g) / math.sqrt(width)
            raise ValueError(init)

        self.W = nn.Parameter(make_w())
        if separate:
            self.W_auto = nn.Parameter(make_w())
        else:
            self.W_auto = None
        B = torch.zeros(width, 4)
        for i in range(4):
            B[i, i] = 1.0
        self.register_buffer("B", B)
        self.to(device)

    def forward(self, x_ids):
        bits = token_bits(x_ids)
        h = torch.zeros(len(x_ids), self.N, device=x_ids.device)
        for t in range(CTX):
            bx = bits[:, t, :] @ self.B.T
            h = fast_phi((h + bx) @ self.W.T)
        outs = []
        Wa = self.W_auto if self.W_auto is not None else self.W
        for t in range(CTX, SEQ_TOTAL):
            h = fast_phi(h @ Wa.T)
            if t in READ_TIMES:
                outs.append((h[:, 12] - h[:, 13]) / SQRT2)
        return torch.stack(outs, dim=1)


def nll(out, y, codes):
    d2 = ((out[:, None, :] - codes[None, :, :]) ** 2).sum(-1)
    logits = -d2 / (2.0 * SIGMA2)
    return F.cross_entropy(logits, y)


def evaluate(model, x_np, y_np, codes, device):
    model.eval()
    total_ce = 0.0; n = 0; correct = 0
    with torch.no_grad():
        for s in range(0, len(y_np), 512):
            xb = torch.from_numpy(x_np[s:s + 512].astype(np.int64)).to(device)
            yb = torch.from_numpy(y_np[s:s + 512].astype(np.int64)).to(device)
            out = model(xb)
            d2 = ((out[:, None, :] - codes[None, :, :]) ** 2).sum(-1)
            logits = -d2 / (2.0 * SIGMA2)
            ce = F.cross_entropy(logits, yb, reduction="sum")
            total_ce += float(ce.item())
            n += len(yb)
            correct += int((logits.argmax(1) == yb).sum().item())
    model.train()
    return total_ce / n, (total_ce / n) / math.log(2.0), correct / n


def train_one(variant, cfg, seed, updates, batch, device, d, codes,
              lr_hi=1e-3, lr_lo=1e-4, init="normal"):
    ytr = torch.from_numpy(d["train"]["y_ids"].astype(np.int64)).to(device)
    xtr = torch.from_numpy(d["train"]["x_ids"].astype(np.int8)).to(device)
    batches, total = full_epoch_batches(seed, batch, updates if updates > 0 else None)
    idx_gpu = torch.from_numpy(batches).to(device)
    if cfg["kind"] == "packed":
        model = PackedTS(cfg["width"], 9000 + seed, device)
    else:
        model = SeqTS(cfg["width"], cfg["separate"], 9000 + seed, device, init=init)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_hi, weight_decay=0.01)
    t0 = time.perf_counter()
    for step in range(total):
        idx = idx_gpu[step]
        xb = xtr[idx].long()
        yb = ytr[idx]
        out = model(xb)
        loss = nll(out, yb, codes)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        frac = step / max(1, total - 1)
        lr = lr_lo + (lr_hi - lr_lo) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.step()
        if (step + 1) % max(1, total // 5) == 0 or step == 0:
            print(f"{variant} s{seed} step {step+1}/{total} loss {float(loss):.4f}", flush=True)
    wall = time.perf_counter() - t0
    va_ce, va_bpc, va_tok = evaluate(model, d["val_eval"]["x_ids"], d["val_eval"]["y_ids"], codes, device)
    te_ce, te_bpc, te_tok = evaluate(model, d["test_eval"]["x_ids"], d["test_eval"]["y_ids"], codes, device)
    params = int(sum(p.numel() for p in model.parameters()))
    if cfg["kind"] == "packed":
        mac = HORIZON_PACKED * cfg["width"] * cfg["width"]
    else:
        mac = SEQ_TOTAL * cfg["width"] * cfg["width"] + CTX * cfg["width"] * 4
    return {
        "variant": variant, "seed": seed, "width": cfg["width"],
        "separate": cfg.get("separate", False), "batch": batch,
        "updates": total, "epoch_windows": total * batch,
        "full_epoch": bool(total * batch == len(ytr)),
        "context": CTX, "horizon": HORIZON_PACKED if cfg["kind"] == "packed" else SEQ_TOTAL,
        "out_bits": OUT_BITS, "sigma2": SIGMA2, "lr_hi": lr_hi, "lr_lo": lr_lo,
        "init": init, "params": params, "mac_per_prediction": mac,
        "val_ce": va_ce, "val_bpc": va_bpc, "val_token_acc": va_tok,
        "test_ce": te_ce, "test_bpc": te_bpc, "test_token_acc": te_tok,
        "wall_seconds": wall, "device": str(device),
    }


def configs():
    return {
        "seq_sep_w724": {"kind": "seq", "width": 724, "separate": True},
        "seq_sep_w1024": {"kind": "seq", "width": 1024, "separate": True},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--updates", type=int, default=0, help="0=full epoch 6144")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--variants", default="all")
    ap.add_argument("--lr-hi", type=float, default=1e-3)
    ap.add_argument("--lr-lo", type=float, default=1e-4)
    ap.add_argument("--init", choices=["normal", "orth"], default="normal")
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = get_data()
    codes = torch.tensor(codebook("simplex15"), dtype=torch.float32, device=device)
    C = configs()
    names = list(C) if args.variants == "all" else args.variants.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    rows = []
    for name in names:
        for seed in seeds:
            row = train_one(name, C[name], seed, args.updates, args.batch, device, d, codes,
                            lr_hi=args.lr_hi, lr_lo=args.lr_lo, init=args.init)
            rows.append(row)
            print(f"{name} s{seed}: val {row['val_token_acc']:.4f}/{row['val_bpc']:.4f} "
                  f"test {row['test_token_acc']:.4f}/{row['test_bpc']:.4f} "
                  f"params={row['params']} mac={row['mac_per_prediction']} wall={row['wall_seconds']:.1f}s",
                  flush=True)
    with (HERE / f"seq_ts_next128_{args.tag}_runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for name in names:
        rs = [r for r in rows if r["variant"] == name]
        summary[name] = {
            "n": len(rs), "width": rs[0]["width"], "params": rs[0]["params"],
            "mac_per_prediction": rs[0]["mac_per_prediction"],
            "val_token_acc_mean": float(np.mean([r["val_token_acc"] for r in rs])),
            "val_bpc_mean": float(np.mean([r["val_bpc"] for r in rs])),
            "test_token_acc_mean": float(np.mean([r["test_token_acc"] for r in rs])),
            "test_token_acc_std": float(np.std([r["test_token_acc"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
            "test_bpc_mean": float(np.mean([r["test_bpc"] for r in rs])),
            "test_bpc_std": float(np.std([r["test_bpc"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
            "wall_seconds_mean": float(np.mean([r["wall_seconds"] for r in rs])),
        }
    out = {"study": "sc_seq_next128_v1", "tag": args.tag, "seeds": seeds,
           "updates_requested": args.updates, "batch": args.batch,
           "lr_hi": args.lr_hi, "lr_lo": args.lr_lo, "init": args.init,
           "summary": summary}
    (HERE / f"seq_ts_next128_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
