"""SC-AB07 extension: separate ingestion/autonomous W on enwik8 byte pilot.

Reuses exact SC-AB07 enwik8_20m raw-byte split/eval/protocol. Variants:
- seq_sep width128 (W for 8 ingestion token steps, W2 for 8 autonomous readout
  steps; params32768=2x baseline/seq, MAC270336 same as seq baseline)
- seq_sep_w90 width90 (params16200 ~ matched to packed/seq 16384; MAC135360)
- seq_periodic2 width128 (alternate W/W2 each step; params32768, MAC270336)
5 paired seeds, batch64 x1000 updates, same NLL/BPB metrics as SC-AB07 main.
Packed and seq_single_w128 references come from sc_ab07_main_runs.csv.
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research" / "arc_tinystories_prefix128_v1"))
sys.path.insert(0, str(HERE))
from arc_core_torch_fast import _PhiFn  # noqa: E402
from run_sc_ab07_enwik8 import (load_byte_split, make_eval_windows, make_codes,
                               nll_loss, evaluate_model, HORIZON, READ_TIMES,
                               CTX, VOCAB, N_EVAL)  # noqa: E402

torch.set_num_threads(1)


def fast_phi(z):
    return _PhiFn.apply(z)


class SeqByteARCSep(nn.Module):
    def __init__(self, width, init_seed, mode, device):
        super().__init__()
        self.N = width
        self.mode = mode
        g = torch.Generator(device="cpu")
        g.manual_seed(int(init_seed))
        self.W = nn.Parameter(torch.randn(width, width, generator=g) / math.sqrt(width))
        self.W2 = nn.Parameter(torch.randn(width, width, generator=g) / math.sqrt(width))
        B = torch.zeros(width, 8)
        for i in range(8):
            B[i, i] = 1.0
        self.register_buffer("B", B)
        self.to(device)

    def forward(self, x_ids):
        Bsz = len(x_ids)
        bits = (2.0 * ((x_ids[..., None] >> torch.arange(8, device=x_ids.device)) & 1).float() - 1.0)
        h = torch.zeros(Bsz, self.N, device=x_ids.device)
        for t in range(CTX):
            bx = bits[:, t, :] @ self.B.T
            Wm = self.W if self.mode == "sep" or (t % 2 == 0) else self.W2
            h = fast_phi((h + bx) @ Wm.T)
        outs = []
        for t in range(CTX, HORIZON):
            Wm = self.W2 if self.mode == "sep" or (t % 2 == 1) else self.W
            h = fast_phi(h @ Wm.T)
            if t in READ_TIMES:
                outs.append((h[:, 12] - h[:, 13]) / math.sqrt(2.0))
        return torch.stack(outs, dim=1)


def train_one(variant, width, mode, seed, updates, batch, device, tr_ids_gpu,
              va_x, va_y, te_x, te_y, codes):
    model = SeqByteARCSep(width, 9000 + seed, mode, device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed + 1)
    pos = rng.integers(CTX, len(tr_ids_gpu), size=(updates, batch)).astype(np.int64)
    offsets = torch.arange(-CTX, 0, device=device, dtype=torch.long)
    pos_t = torch.from_numpy(pos).to(device)
    t0 = time.perf_counter()
    for step in range(updates):
        p = pos_t[step]
        x_ids = tr_ids_gpu[p[:, None] + offsets[None, :]]
        y_ids = tr_ids_gpu[p]
        out = model(x_ids)
        loss = nll_loss(out, y_ids, codes)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        frac = step / max(1, updates - 1)
        lr = 3e-4 + (3e-3 - 3e-4) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.step()
    wall = time.perf_counter() - t0
    val = evaluate_model(model, va_x, va_y, codes, device)
    test = evaluate_model(model, te_x, te_y, codes, device)
    params = int(sum(p.numel() for p in model.parameters()))
    mac = HORIZON * width * width + CTX * width * 8
    return {
        "variant": variant, "seed": seed, "width": width, "batch": batch,
        "updates": updates, "context": CTX, "horizon": HORIZON,
        "read_times": json.dumps(READ_TIMES), "vocab": VOCAB, "sigma2": 0.5,
        "params": params, "mac_per_prediction": mac,
        "val_ce": val["ce"], "val_nats_per_token": val["nats_per_token"],
        "val_bits_per_byte": val["bits_per_byte"], "val_token_acc": val["token_acc"],
        "val_bit_mse": val["bit_mse"], "val_bit_sign_acc": val["bit_sign_acc"],
        "test_ce": test["ce"], "test_nats_per_token": test["nats_per_token"],
        "test_bits_per_byte": test["bits_per_byte"], "test_token_acc": test["token_acc"],
        "test_bit_mse": test["bit_mse"], "test_bit_sign_acc": test["bit_sign_acc"],
        "wall_seconds": wall, "device": str(device),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--updates", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, te, n, n_val, n_test = load_byte_split()
    va_x, va_y = make_eval_windows(va)
    te_x, te_y = make_eval_windows(te)
    codes = make_codes().to(device)
    tr_ids_gpu = torch.from_numpy(tr).to(device=device, dtype=torch.long)
    seeds = [int(x) for x in args.seeds.split(",")]
    specs = [("seq_sep_w128", 128, "sep"), ("seq_sep_w90", 90, "sep"),
             ("seq_periodic2_w128", 128, "periodic2")]
    rows = []
    for variant, width, mode in specs:
        for seed in seeds:
            row = train_one(variant, width, mode, seed, args.updates, args.batch,
                            device, tr_ids_gpu, va_x, va_y, te_x, te_y, codes)
            rows.append(row)
            print(f"{variant} s{seed}: val bpb={row['val_bits_per_byte']:.4f} "
                  f"test bpb={row['test_bits_per_byte']:.4f} tok={row['test_token_acc']:.4f} "
                  f"params={row['params']} mac={row['mac_per_prediction']} wall={row['wall_seconds']:.1f}s",
                  flush=True)
    with (HERE / f"sc_ab07_sep_{args.tag}_runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    ref_path = HERE / f"sc_ab07_{args.tag}_runs.csv"
    if not ref_path.exists():
        ref_path = HERE / "sc_ab07_main_runs.csv"
    ref = list(csv.DictReader(ref_path.open(encoding="utf-8")))
    ref_by = {}
    for v in ("packed", "seq"):
        ref_by[v] = {int(r["seed"]): r for r in ref if r["variant"] == v}

    def mean(rs, key):
        return float(np.mean([float(r[key]) for r in rs]))

    def std(rs, key):
        return float(np.std([float(r[key]) for r in rs], ddof=1))

    summary = {}
    for variant, width, mode in specs:
        rs = [r for r in rows if r["variant"] == variant]
        wins_packed_bpb = sum(float(r["test_bits_per_byte"]) < float(ref_by["packed"][int(r["seed"])]["test_bits_per_byte"]) for r in rs)
        wins_seq_bpb = sum(float(r["test_bits_per_byte"]) < float(ref_by["seq"][int(r["seed"])]["test_bits_per_byte"]) for r in rs)
        wins_packed_tok = sum(float(r["test_token_acc"]) > float(ref_by["packed"][int(r["seed"])]["test_token_acc"]) for r in rs)
        wins_seq_tok = sum(float(r["test_token_acc"]) > float(ref_by["seq"][int(r["seed"])]["test_token_acc"]) for r in rs)
        summary[variant] = {
            "n": len(rs), "params": rs[0]["params"], "mac_per_prediction": rs[0]["mac_per_prediction"],
            "val_bits_per_byte_mean": mean(rs, "val_bits_per_byte"),
            "val_bits_per_byte_std": std(rs, "val_bits_per_byte"),
            "test_bits_per_byte_mean": mean(rs, "test_bits_per_byte"),
            "test_bits_per_byte_std": std(rs, "test_bits_per_byte"),
            "test_nats_per_token_mean": mean(rs, "test_nats_per_token"),
            "test_token_acc_mean": mean(rs, "test_token_acc"),
            "test_token_acc_std": std(rs, "test_token_acc"),
            "test_bit_mse_mean": mean(rs, "test_bit_mse"),
            "test_bit_sign_acc_mean": mean(rs, "test_bit_sign_acc"),
            "wall_seconds_mean": mean(rs, "wall_seconds"),
            "paired_bpb_wins_vs_packed": wins_packed_bpb,
            "paired_bpb_wins_vs_seq_single": wins_seq_bpb,
            "paired_token_wins_vs_packed": wins_packed_tok,
            "paired_token_wins_vs_seq_single": wins_seq_tok,
        }
    out = {"study": "sc_ab07_enwik8_sep_v1", "tag": args.tag, "seeds": seeds,
           "updates": args.updates, "batch": args.batch, "summary": summary}
    (HERE / f"sc_ab07_sep_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
