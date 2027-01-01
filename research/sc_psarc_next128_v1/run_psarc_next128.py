"""PS-ARC phase-separated sequential ARC on fresh next128 20MiB.

Derived architecture (NOT Original ARC): fixed phi, fixed pre-state input map
B, fixed readout codebook/codebook coordinates, dense role-separated weights:
  ingestion (8 context tokens): h = phi((h + B x_t) W_in^T)
  autonomous (prep4 + 15 readout steps): h = phi(h W_auto[t % K]^T)
K=1 is the previously validated separate-W variant; K=2/3 cycle multiple
dense autonomous compute matrices (same MAC at fixed width, extra params).
Init options: normal fan-in 1/sqrt(N), orthogonal QR (spectral norm 1).
Validation-only lr selection; fixed fresh next128 split and existing
packed ARC1024 / matched TF / strong TF baselines.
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
from tinystories_data_next128 import CTX, codebook, full_epoch_batches, get_data  # noqa: E402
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


class PSARC(nn.Module):
    def __init__(self, width, cycle, init_seed, device, init="orth", inject_scale=1.0,
                 prep=PREP):
        super().__init__()
        self.N = width
        self.K = cycle
        self.prep = int(prep)
        self.init = init
        self.inject_scale = float(inject_scale)
        g = torch.Generator(device="cpu")
        g.manual_seed(int(init_seed))

        def make_w():
            if init == "orth":
                q, _ = torch.linalg.qr(torch.randn(width, width, generator=g))
                return q
            if init == "normal":
                return torch.randn(width, width, generator=g) / math.sqrt(width)
            raise ValueError(init)

        self.W_in = nn.Parameter(make_w())
        self.W_auto = nn.ParameterList([nn.Parameter(make_w()) for _ in range(cycle)])
        B = torch.zeros(width, 4)
        for i in range(4):
            B[i, i] = self.inject_scale
        self.register_buffer("B", B)
        self.to(device)

    def forward(self, x_ids):
        bits = token_bits(x_ids)
        h = torch.zeros(len(x_ids), self.N, device=x_ids.device)
        for t in range(CTX):
            bx = bits[:, t, :] @ self.B.T
            h = fast_phi((h + bx) @ self.W_in.T)
        outs = []
        total = CTX + self.prep + OUT_BITS
        for t in range(CTX, total):
            Wa = self.W_auto[(t - CTX) % self.K]
            h = fast_phi(h @ Wa.T)
            if t >= CTX + self.prep:
                outs.append((h[:, 12] - h[:, 13]) / SQRT2)
        return torch.stack(outs, dim=1)


def nll(out, y, codes):
    d2 = ((out[:, None, :] - codes[None, :, :]) ** 2).sum(-1)
    logits = -d2 / (2.0 * SIGMA2)
    return F.cross_entropy(logits, y)


TAUS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0]


def _collect(model, x_np, y_np, device):
    model.eval()
    outs = []
    ys = []
    with torch.no_grad():
        for s in range(0, len(y_np), 512):
            xb = torch.from_numpy(x_np[s:s + 512].astype(np.int64)).to(device)
            yb = torch.from_numpy(y_np[s:s + 512].astype(np.int64)).to(device)
            outs.append(model(xb).detach())
            ys.append(yb)
    model.train()
    return torch.cat(outs, 0), torch.cat(ys, 0)


def _ce_at(out, y, codes, tau):
    d2 = ((out[:, None, :] - codes[None, :, :]) ** 2).sum(-1)
    logits = -d2 / (2.0 * SIGMA2 * tau)
    ce = F.cross_entropy(logits, y, reduction="sum")
    return float(ce.item()) / len(y), (logits.argmax(1) == y).float().mean().item()


def evaluate(model, x_np, y_np, codes, device):
    out, y = _collect(model, x_np, y_np, device)
    ce_nat, tok = _ce_at(out, y, codes, 1.0)
    return ce_nat, ce_nat / math.log(2.0), tok, out, y


def calibration_eval(model, x_np, y_np, codes, device):
    """Validation-only post-hoc temperature fit for the fixed-distance decoder."""
    out, y = _collect(model, x_np, y_np, device)
    ces = {}
    for tau in TAUS:
        ce, _ = _ce_at(out, y, codes, tau)
        ces[tau] = ce
    best_tau = min(TAUS, key=lambda t: ces[t])
    ce, tok = _ce_at(out, y, codes, best_tau)
    return best_tau, ce / math.log(2.0), tok


def train_one(variant, cfg, seed, updates, batch, device, d, codes,
              lr_hi=1e-3, lr_lo=1e-4, init="orth", inject_scale=1.0,
              ema_decays=(), prep=PREP, save_prefix=None):
    ytr = torch.from_numpy(d["train"]["y_ids"].astype(np.int64)).to(device)
    xtr = torch.from_numpy(d["train"]["x_ids"].astype(np.int8)).to(device)
    batches, total = full_epoch_batches(seed, batch, updates if updates > 0 else None)
    idx_gpu = torch.from_numpy(batches).to(device)
    model = PSARC(cfg["width"], cfg["cycle"], 9000 + seed, device, init=init,
                  inject_scale=inject_scale, prep=prep)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_hi, weight_decay=0.01)
    plist = list(model.parameters())
    emas = {dcy: [p.detach().clone() for p in plist] for dcy in ema_decays}
    t0 = time.perf_counter()
    for step in range(total):
        idx = idx_gpu[step]
        xb = xtr[idx].long()
        yb = ytr[idx]
        out = model(xb)
        loss = nll(out, yb, codes)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        frac = step / max(1, total - 1)
        lr = lr_lo + (lr_hi - lr_lo) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.step()
        if emas:
            with torch.no_grad():
                for dcy in ema_decays:
                    for s, p in zip(emas[dcy], plist):
                        s.mul_(dcy).add_(p.detach(), alpha=1.0 - dcy)
        if (step + 1) % max(1, total // 5) == 0 or step == 0:
            print(f"{variant} s{seed} step {step+1}/{total} loss {float(loss):.4f}", flush=True)
    wall = time.perf_counter() - t0
    va_ce, va_bpc, va_tok, _, _ = evaluate(model, d["val_eval"]["x_ids"], d["val_eval"]["y_ids"], codes, device)
    te_ce, te_bpc, te_tok, te_out, te_y = evaluate(model, d["test_eval"]["x_ids"], d["test_eval"]["y_ids"], codes, device)
    tau_val, va_bpc_cal, _ = calibration_eval(model, d["val_eval"]["x_ids"], d["val_eval"]["y_ids"], codes, device)
    te_ce_cal, _ = _ce_at(te_out, te_y, codes, tau_val)
    te_bpc_cal = te_ce_cal / math.log(2.0)
    params = int(sum(p.numel() for p in model.parameters()))
    n = cfg["width"]
    horizon = CTX + prep + OUT_BITS
    mac = (CTX + prep + OUT_BITS) * n * n + CTX * n * 4
    if save_prefix:
        torch.save({"variant": variant, "seed": seed, "cfg": cfg,
                    "prep": prep, "init": init, "inject_scale": inject_scale,
                    "weights": "raw",
                    "state_dict": model.state_dict()}, f"{save_prefix}_{variant}_s{seed}_raw.pt")
    row = {
        "variant": variant, "seed": seed, "width": n, "cycle": cfg["cycle"],
        "prep": prep,
        "batch": batch, "updates": total, "epoch_windows": total * batch,
        "full_epoch": bool(total * batch == len(ytr)),
        "context": CTX, "horizon": horizon, "out_bits": OUT_BITS,
        "sigma2": SIGMA2, "lr_hi": lr_hi, "lr_lo": lr_lo, "init": init,
        "inject_scale": inject_scale,
        "ema_decays": ";".join(str(x) for x in ema_decays),
        "params": params, "mac_per_prediction": mac,
        "val_ce": va_ce, "val_bpc": va_bpc, "val_token_acc": va_tok,
        "test_ce": te_ce, "test_bpc": te_bpc, "test_token_acc": te_tok,
        "tau_val": tau_val, "val_bpc_cal": va_bpc_cal, "test_bpc_cal": te_bpc_cal,
        "wall_seconds": wall, "device": str(device),
    }
    if emas:
        raw = [p.detach().clone() for p in plist]
        for dcy in ema_decays:
            pre = "ema" + str(dcy).replace(".", "")
            with torch.no_grad():
                for p, s in zip(plist, emas[dcy]):
                    p.copy_(s)
            if save_prefix:
                torch.save({"variant": variant, "seed": seed, "cfg": cfg,
                            "prep": prep, "init": init, "inject_scale": inject_scale,
                            "weights": pre,
                            "state_dict": model.state_dict()}, f"{save_prefix}_{variant}_s{seed}_{pre}.pt")
            va_ce, va_bpc, va_tok, _, _ = evaluate(model, d["val_eval"]["x_ids"], d["val_eval"]["y_ids"], codes, device)
            te_ce, te_bpc, te_tok, te_out, te_y = evaluate(model, d["test_eval"]["x_ids"], d["test_eval"]["y_ids"], codes, device)
            tau_val, va_bpc_cal, _ = calibration_eval(model, d["val_eval"]["x_ids"], d["val_eval"]["y_ids"], codes, device)
            te_ce_cal, _ = _ce_at(te_out, te_y, codes, tau_val)
            row[f"{pre}_val_token_acc"] = va_tok
            row[f"{pre}_val_bpc"] = va_bpc
            row[f"{pre}_test_token_acc"] = te_tok
            row[f"{pre}_test_bpc"] = te_bpc
            row[f"{pre}_tau_val"] = tau_val
            row[f"{pre}_val_bpc_cal"] = va_bpc_cal
            row[f"{pre}_test_bpc_cal"] = te_ce_cal / math.log(2.0)
        with torch.no_grad():
            for p, r in zip(plist, raw):
                p.copy_(r)
        del raw
    return row


def configs():
    return {
        "psarc_k1_w724": {"width": 724, "cycle": 1},
        "psarc_k2_w591": {"width": 591, "cycle": 2},
        "psarc_k2_w724": {"width": 724, "cycle": 2},
        "psarc_k3_w512": {"width": 512, "cycle": 3},
        "psarc_k3_w724": {"width": 724, "cycle": 3},
        "psarc_k4_w458": {"width": 458, "cycle": 4},
        "psarc_k4_w512": {"width": 512, "cycle": 4},
        "psarc_k5_w418": {"width": 418, "cycle": 5},
        "psarc_k6_w387": {"width": 387, "cycle": 6},
        "psarc_k8_w341": {"width": 341, "cycle": 8},
        "psarc_k10_w306": {"width": 306, "cycle": 10},
        "psarc_k12_w281": {"width": 281, "cycle": 12},
        "psarc_k16_w248": {"width": 248, "cycle": 16},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--updates", type=int, default=0, help="0=full epoch 5120")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--variants", default="all")
    ap.add_argument("--lr-hi", type=float, default=1e-3)
    ap.add_argument("--lr-lo", type=float, default=1e-4)
    ap.add_argument("--init", choices=["normal", "orth"], default="orth")
    ap.add_argument("--inject-scale", type=float, default=1.0)
    ap.add_argument("--ema-decays", default="")
    ap.add_argument("--prep", type=int, default=PREP)
    ap.add_argument("--save-checkpoint", default="")
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    ema_decays = tuple(float(x) for x in args.ema_decays.split(",") if x.strip())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = get_data()
    codes = torch.tensor(codebook("simplex15"), dtype=torch.float32, device=device)
    C = configs()
    names = list(C) if args.variants == "all" else args.variants.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    rows = []
    for name in names:
        for seed in seeds:
            save_prefix = f"{args.save_checkpoint}" if args.save_checkpoint else None
            row = train_one(name, C[name], seed, args.updates, args.batch, device, d, codes,
                            lr_hi=args.lr_hi, lr_lo=args.lr_lo, init=args.init,
                            inject_scale=args.inject_scale, ema_decays=ema_decays,
                            prep=args.prep, save_prefix=save_prefix)
            rows.append(row)
            print(f"{name} s{seed}: val {row['val_token_acc']:.4f}/{row['val_bpc']:.4f} "
                  f"test {row['test_token_acc']:.4f}/{row['test_bpc']:.4f} "
                  f"params={row['params']} mac={row['mac_per_prediction']} wall={row['wall_seconds']:.1f}s",
                  flush=True)
    with (HERE / f"psarc_next128_{args.tag}_runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    summary = {}
    for name in names:
        rs = [r for r in rows if r["variant"] == name]
        summary[name] = {
            "n": len(rs), "width": rs[0]["width"], "cycle": rs[0]["cycle"],
            "prep": rs[0]["prep"],
            "params": rs[0]["params"], "mac_per_prediction": rs[0]["mac_per_prediction"],
            "val_token_acc_mean": float(np.mean([r["val_token_acc"] for r in rs])),
            "val_bpc_mean": float(np.mean([r["val_bpc"] for r in rs])),
            "test_token_acc_mean": float(np.mean([r["test_token_acc"] for r in rs])),
            "test_token_acc_std": float(np.std([r["test_token_acc"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
            "test_bpc_mean": float(np.mean([r["test_bpc"] for r in rs])),
            "test_bpc_std": float(np.std([r["test_bpc"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
            "val_bpc_cal_mean": float(np.mean([r["val_bpc_cal"] for r in rs])),
            "test_bpc_cal_mean": float(np.mean([r["test_bpc_cal"] for r in rs])),
            "tau_val_mean": float(np.mean([r["tau_val"] for r in rs])),
            "wall_seconds_mean": float(np.mean([r["wall_seconds"] for r in rs])),
        }
        ema_keys = [k for k in rs[0] if k.startswith("ema") and k.endswith(
            ("_val_token_acc", "_val_bpc", "_test_token_acc", "_test_bpc",
             "_val_bpc_cal", "_test_bpc_cal"))]
        if ema_keys:
            summary[name]["ema"] = {}
            for k in ema_keys:
                vals = [float(r[k]) for r in rs]
                summary[name]["ema"][k] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(rs) > 1 else 0.0,
                }
    out = {"study": "sc_psarc_next128_v1", "tag": args.tag, "seeds": seeds,
           "updates_requested": args.updates, "batch": args.batch,
           "lr_hi": args.lr_hi, "lr_lo": args.lr_lo, "init": args.init,
           "inject_scale": args.inject_scale, "prep": args.prep,
           "ema_decays": list(ema_decays), "summary": summary}
    (HERE / f"psarc_next128_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
