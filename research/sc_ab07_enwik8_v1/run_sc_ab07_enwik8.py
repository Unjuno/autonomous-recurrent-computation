"""SC-AB07 language pilot: enwik8 byte-level packed vs sequential ARC.

Reuses existing enwik8_20m.txt raw-byte 90/5/5 split/tokenization (vocab256,
next byte from context8). Pure packed one-shot Original ARC vs derived
fixed-W/phi/B pre-state sequential ARC, matched width128, batch64, updates1000,
tokens, params, and near-matched MAC (sequential +3.1% B).
Metrics: bits/byte (bpc, = nats/token / ln2) via fixed 256 binary codebook
Gaussian NLL sigma2=0.5, plus token accuracy and bit MSE/sign acc.
5 paired seeds; test evaluated only after training without selection.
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
sys.path.insert(0, str(ROOT / "research" / "arc_tinystories_prefix128_v1"))
from arc_core_torch_fast import _PhiFn  # noqa: E402

torch.set_num_threads(1)
SQRT2 = math.sqrt(2.0)
DATA_PATH = ROOT / "research" / "arc_lm" / "data" / "enwik8_20m.txt"
VOCAB = 256
CTX = 8
HORIZON = 16
READ_TIMES = list(range(8, 16))
N_EVAL = 8192
WIDTH = 128
SIGMA2 = 0.5


def fast_phi(z):
    return _PhiFn.apply(z)


def load_byte_split():
    raw = np.frombuffer(DATA_PATH.read_bytes(), dtype=np.uint8).astype(np.int64)
    n = len(raw)
    n_test = int(n * 0.05)
    n_val = int(n * 0.05)
    tr = raw[: n - n_val - n_test]
    va = raw[n - n_val - n_test: n - n_test]
    te = raw[n - n_test:]
    return tr, va, te, n, n_val, n_test


def make_eval_windows(ids, n=N_EVAL):
    pos = np.linspace(CTX, len(ids) - 1, n).astype(np.int64)
    x = np.stack([ids[pos - (CTX - j)] for j in range(CTX)], axis=1)
    y = ids[pos]
    return x, y


def bits_for_ids(ids):
    ids = np.asarray(ids, dtype=np.int64)
    return (2.0 * ((ids[..., None] >> np.arange(8)) & 1) - 1.0).astype(np.float32)


def make_codes():
    ids = np.arange(VOCAB, dtype=np.int64)
    return torch.tensor(bits_for_ids(ids), dtype=torch.float32)


class PackedByteARC(nn.Module):
    def __init__(self, width, init_seed, device):
        super().__init__()
        self.N = width
        g = torch.Generator(device="cpu")
        g.manual_seed(int(init_seed))
        self.W = nn.Parameter(torch.randn(width, width, generator=g) / math.sqrt(width))
        self.to(device)

    def forward(self, x_ids):
        # x_ids (B,8) int64
        B = len(x_ids)
        bits = (2.0 * ((x_ids[..., None] >> torch.arange(8, device=x_ids.device)) & 1).float() - 1.0)
        x = torch.zeros(B, self.N, device=x_ids.device)
        x[:, : CTX * 8] = bits.reshape(B, CTX * 8)
        h = x
        outs = []
        for t in range(HORIZON):
            h = fast_phi(h @ self.W.T)
            if t in READ_TIMES:
                outs.append((h[:, 12] - h[:, 13]) / SQRT2)
        return torch.stack(outs, dim=1)


class SeqByteARC(nn.Module):
    def __init__(self, width, init_seed, device):
        super().__init__()
        self.N = width
        g = torch.Generator(device="cpu")
        g.manual_seed(int(init_seed))
        self.W = nn.Parameter(torch.randn(width, width, generator=g) / math.sqrt(width))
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
            h = fast_phi((h + bx) @ self.W.T)
        outs = []
        for t in range(CTX, HORIZON):
            h = fast_phi(h @ self.W.T)
            if t in READ_TIMES:
                outs.append((h[:, 12] - h[:, 13]) / SQRT2)
        return torch.stack(outs, dim=1)


def nll_loss(out_bits, y, codes, sigma2=SIGMA2):
    d2 = ((out_bits[:, None, :] - codes[None, :, :]) ** 2).sum(-1)
    logits = -d2 / (2.0 * sigma2)
    return F.cross_entropy(logits, y)


def evaluate_model(model, x_ids, y_ids, codes, device):
    model.eval()
    total_ce = 0.0
    total_tok = 0
    total_correct = 0
    total_mse = 0.0
    total_sign = 0
    total_sign_n = 0
    with torch.no_grad():
        for s in range(0, len(x_ids), 512):
            xb = torch.from_numpy(x_ids[s:s + 512]).to(device)
            yb = torch.from_numpy(y_ids[s:s + 512]).to(device)
            out = model(xb)
            d2 = ((out[:, None, :] - codes[None, :, :]) ** 2).sum(-1)
            logits = -d2 / (2.0 * SIGMA2)
            loss = F.cross_entropy(logits, yb, reduction="sum")
            total_ce += float(loss.item())
            total_tok += len(yb)
            total_correct += int((logits.argmax(dim=1) == yb).sum().item())
            target_bits = codes[yb]
            total_mse += float(((out - target_bits) ** 2).sum().item())
            total_sign += int(((out >= 0) == (target_bits >= 0)).sum().item())
            total_sign_n += target_bits.numel()
    model.train()
    return {
        "ce": total_ce / total_tok,
        "nats_per_token": total_ce / total_tok,
        "bits_per_byte": (total_ce / total_tok) / math.log(2.0),
        "token_acc": total_correct / total_tok,
        "bit_mse": total_mse / total_sign_n,
        "bit_sign_acc": total_sign / total_sign_n,
    }


def train_variant(kind, seed, updates, batch, width, device, tr_ids_gpu, va_x, va_y, te_x, te_y, codes):
    model = PackedByteARC(width, 9000 + seed, device) if kind == "packed" else SeqByteARC(width, 9000 + seed, device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed + 1)
    n_tr = len(tr_ids_gpu)
    pos = rng.integers(CTX, n_tr, size=(updates, batch)).astype(np.int64)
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
    mac = HORIZON * width * width + (CTX * width * 8 if kind == "seq" else 0)
    return {
        "variant": kind, "seed": seed, "width": width, "batch": batch,
        "updates": updates, "tokens_per_update": batch, "context": CTX,
        "horizon": HORIZON, "read_times": json.dumps(READ_TIMES),
        "vocab": VOCAB, "sigma2": SIGMA2,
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
    ap.add_argument("--width", type=int, default=WIDTH)
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, te, n, n_val, n_test = load_byte_split()
    va_x, va_y = make_eval_windows(va)
    te_x, te_y = make_eval_windows(te)
    codes = make_codes().to(device)
    tr_ids_gpu = torch.from_numpy(tr).to(device=device, dtype=torch.long)
    # Baselines: unigram on full train; matched64k-window context8 majority on seed0 train stream.
    counts = np.bincount(tr, minlength=VOCAB).astype(np.float64)
    p = (counts + 1.0) / (counts.sum() + VOCAB)
    mode = int(np.argmax(counts))
    rng_b = np.random.default_rng(1)
    n_match = 64 * 1000
    pos = rng_b.integers(CTX, len(tr), size=n_match)
    xm = np.stack([tr[pos - (CTX - j)] for j in range(CTX)], axis=1)
    ym = tr[pos]
    keys = np.zeros(n_match, dtype=np.uint64)
    for j in range(CTX):
        keys = keys * np.uint64(256) + xm[:, j].astype(np.uint64)
    order = np.lexsort((ym, keys))
    ks, ys = keys[order], ym[order]
    uniq, starts = np.unique(ks, return_index=True)
    ends = np.r_[starts[1:], len(ks)]
    mapping = {}
    for k, s0, e0 in zip(uniq, starts, ends):
        vals = ys[s0:e0]
        mapping[int(k)] = int(np.bincount(vals, minlength=VOCAB).argmax())
    def maj_eval(x_ids, y_ids):
        k = np.zeros(len(y_ids), dtype=np.uint64)
        for j in range(CTX):
            k = k * np.uint64(256) + x_ids[:, j].astype(np.uint64)
        pred = np.array([mapping.get(int(z), mode) for z in k], dtype=np.int64)
        return {"token_acc": float(np.mean(pred == y_ids)),
                "n_contexts_seen": len(mapping)}
    baselines = {
        "data_path": str(DATA_PATH), "data_bytes": int(n),
        "split": {"train": len(tr), "val": len(va), "test": len(te),
                  "n_val": int(n_val), "n_test": int(n_test)},
        "n_eval": N_EVAL, "vocab": VOCAB, "context": CTX,
        "unigram": {
            "mode_token": mode,
            "val_token_acc": float(np.mean(va_y == mode)),
            "val_bits_per_byte_smoothed": float(-np.mean(np.log2(p[va_y]))),
            "test_token_acc": float(np.mean(te_y == mode)),
            "test_bits_per_byte_smoothed": float(-np.mean(np.log2(p[te_y]))),
        },
        "context8_majority_matched_64k_seed1": {
            "train_windows_sampled": n_match,
            "val": maj_eval(va_x, va_y),
            "test": maj_eval(te_x, te_y),
        },
    }
    (HERE / f"baselines_{args.tag}.json").write_text(json.dumps(baselines, indent=2) + "\n", encoding="utf-8")
    seeds = [int(x) for x in args.seeds.split(",")]
    rows = []
    for kind in ("packed", "seq"):
        for seed in seeds:
            row = train_variant(kind, seed, args.updates, args.batch, args.width, device,
                                tr_ids_gpu, va_x, va_y, te_x, te_y, codes)
            rows.append(row)
            print(f"{kind} s{seed}: val bpb={row['val_bits_per_byte']:.4f} tok={row['val_token_acc']:.4f} "
                  f"test bpb={row['test_bits_per_byte']:.4f} tok={row['test_token_acc']:.4f} "
                  f"params={row['params']} mac={row['mac_per_prediction']} wall={row['wall_seconds']:.1f}s",
                  flush=True)
    with (HERE / f"sc_ab07_{args.tag}_runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for kind in ("packed", "seq"):
        rs = [r for r in rows if r["variant"] == kind]
        summary[kind] = {
            "n": len(rs), "params": rs[0]["params"],
            "mac_per_prediction": rs[0]["mac_per_prediction"],
            "val_bits_per_byte_mean": float(np.mean([r["val_bits_per_byte"] for r in rs])),
            "val_bits_per_byte_std": float(np.std([r["val_bits_per_byte"] for r in rs], ddof=1)),
            "test_bits_per_byte_mean": float(np.mean([r["test_bits_per_byte"] for r in rs])),
            "test_bits_per_byte_std": float(np.std([r["test_bits_per_byte"] for r in rs], ddof=1)),
            "test_nats_per_token_mean": float(np.mean([r["test_nats_per_token"] for r in rs])),
            "test_token_acc_mean": float(np.mean([r["test_token_acc"] for r in rs])),
            "test_token_acc_std": float(np.std([r["test_token_acc"] for r in rs], ddof=1)),
            "test_bit_mse_mean": float(np.mean([r["test_bit_mse"] for r in rs])),
            "test_bit_sign_acc_mean": float(np.mean([r["test_bit_sign_acc"] for r in rs])),
            "wall_seconds_mean": float(np.mean([r["wall_seconds"] for r in rs])),
        }
    out = {"study": "sc_ab07_enwik8_v1", "tag": args.tag, "seeds": seeds,
           "updates": args.updates, "batch": args.batch, "width": args.width,
           "sigma2": SIGMA2, "baselines": baselines, "summary": summary}
    (HERE / f"sc_ab07_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
