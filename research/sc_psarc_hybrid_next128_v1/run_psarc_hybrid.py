"""Derived PS-ARC hybrid next-token experiments (NOT Original ARC).

Same fixed phi, fixed pre-state injection structure, dense role-separated
ingestion W_in and cycled autonomous W_auto[0..K-1], orthogonal init, and
fresh next128 20MiB split as sc_psarc_next128_v1.  This study tests the Track C
derived interfaces:
  - fixed 15-bit simplex output decoder (baseline PS-ARC; prep + 15 readouts)
  - learned 16-way output head (small output interface; prep only)
  - learned token embedding vs fixed 4-bit injection (ablation)
  - tied vs untied embedding/output head
The Original ARC (`arc/core.py`) is unchanged and these variants are clearly
derived, not Original ARC.
"""
from __future__ import annotations
import argparse
import csv
import importlib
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
sys.path.insert(0, str(ROOT / "research" / "arc_tinystories_nextnext128_v1"))
sys.path.insert(0, str(ROOT / "research" / "arc_tinystories_prefix128_v1"))
from arc_core_torch_fast import _PhiFn  # noqa: E402

CTX = 8
VOCAB = 16
BITS = 4
OUT_BITS = 15
SIGMA2 = 0.125 * OUT_BITS * 0.5
SQRT2 = math.sqrt(2.0)
TAUS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0]


def fast_phi(z):
    return _PhiFn.apply(z)


def token_bits(x_ids):
    sh = torch.arange(4, device=x_ids.device, dtype=torch.long)
    return 2.0 * (((x_ids.long().unsqueeze(-1) >> sh) & 1).float()) - 1.0


def bits_binary4_ids():
    ids = torch.arange(VOCAB, dtype=torch.long)[:, None]
    sh = torch.arange(4, dtype=torch.long)
    return 2.0 * (((ids >> sh) & 1).float()) - 1.0


class HybridARC(nn.Module):
    def __init__(self, cfg, init_seed, device, init="orth", inject_scale=7.0):
        super().__init__()
        self.cfg = cfg
        self.N = cfg["width"]
        self.K = cfg["cycle"]
        self.prep = cfg["prep"]
        self.init = init
        self.inject_scale = float(inject_scale)
        self.learn_embed = cfg["learn_embed"]
        self.learn_head = cfg["learn_head"]
        self.tied = cfg["tied"]
        self.tied_div_beta = bool(cfg.get("tied_div_beta", False))
        self.head_scale = self.inject_scale if self.tied_div_beta else 1.0
        g = torch.Generator(device="cpu")
        g.manual_seed(int(init_seed))

        def make_w():
            if init == "orth":
                q, _ = torch.linalg.qr(torch.randn(self.N, self.N, generator=g))
                return q
            if init == "normal":
                return torch.randn(self.N, self.N, generator=g) / math.sqrt(self.N)
            raise ValueError(init)

        self.W_in = nn.Parameter(make_w())
        self.W_auto = nn.ParameterList([nn.Parameter(make_w()) for _ in range(self.K)])
        if self.learn_embed:
            # Initialize exactly as the fixed 4-bit injection scaled by beta.
            e = torch.zeros(VOCAB, self.N)
            e[:, :4] = self.inject_scale * bits_binary4_ids()
            self.E = nn.Parameter(e)
        else:
            B = torch.zeros(self.N, 4)
            for i in range(4):
                B[i, i] = self.inject_scale
            self.register_buffer("B", B)
        if self.learn_head and not (self.tied and self.learn_embed):
            self.H = nn.Parameter(torch.randn(VOCAB, self.N, generator=g) / math.sqrt(self.N))
            self.hbias = nn.Parameter(torch.zeros(VOCAB))
        self.to(device)

    def forward(self, x_ids):
        h = torch.zeros(len(x_ids), self.N, device=x_ids.device)
        if self.learn_embed:
            for t in range(CTX):
                h = fast_phi((h + self.E[x_ids[:, t].long()]) @ self.W_in.T)
        else:
            bits = token_bits(x_ids)
            for t in range(CTX):
                bx = bits[:, t, :] @ self.B.T
                h = fast_phi((h + bx) @ self.W_in.T)
        for t in range(self.prep):
            Wa = self.W_auto[t % self.K]
            h = fast_phi(h @ Wa.T)
        if self.learn_head:
            Wout = self.E if (self.tied and self.learn_embed) else self.H
            logits = (h @ Wout.T) / self.head_scale
            if not (self.tied and self.learn_embed):
                logits = logits + self.hbias
            return logits
        outs = []
        for t in range(OUT_BITS):
            Wa = self.W_auto[(self.prep + t) % self.K]
            h = fast_phi(h @ Wa.T)
            outs.append((h[:, 12] - h[:, 13]) / SQRT2)
        return torch.stack(outs, dim=1)


def configs():
    # Widths chosen near matched effective parameters (~1.048M) across interface
    # variants; add wider/narrower probes as experiments demand.
    base = {
        "psarc_fixed_k6_w387": dict(width=387, cycle=6, prep=4, learn_embed=False, learn_head=False, tied=False),
        "psarc_head_k6_w387": dict(width=387, cycle=6, prep=4, learn_embed=False, learn_head=True, tied=False),
        "psarc_eh_tied_k6_w385": dict(width=385, cycle=6, prep=4, learn_embed=True, learn_head=True, tied=True),
        "psarc_eh_tiedb_k6_w385": dict(width=385, cycle=6, prep=4, learn_embed=True, learn_head=True, tied=True, tied_div_beta=True),
        "psarc_eh_untied_k6_w385": dict(width=385, cycle=6, prep=4, learn_embed=True, learn_head=True, tied=False),
        "psarc_head_k6_w387_p0": dict(width=387, cycle=6, prep=0, learn_embed=False, learn_head=True, tied=False),
        "psarc_head_k6_w387_p8": dict(width=387, cycle=6, prep=8, learn_embed=False, learn_head=True, tied=False),
        "psarc_head_k6_w387_p12": dict(width=387, cycle=6, prep=12, learn_embed=False, learn_head=True, tied=False),
        "psarc_head_k5_w417_p16": dict(width=417, cycle=5, prep=16, learn_embed=False, learn_head=True, tied=False),
        "psarc_head_k6_w387_p16": dict(width=387, cycle=6, prep=16, learn_embed=False, learn_head=True, tied=False),
        "psarc_head_k7_w361_p16": dict(width=361, cycle=7, prep=16, learn_embed=False, learn_head=True, tied=False),
        "psarc_head_k10_w308_p16": dict(width=308, cycle=10, prep=16, learn_embed=False, learn_head=True, tied=False),
        "psarc_head_k6_w387_p17": dict(width=387, cycle=6, prep=17, learn_embed=False, learn_head=True, tied=False),
        "psarc_head_k6_w387_p20": dict(width=387, cycle=6, prep=20, learn_embed=False, learn_head=True, tied=False),
        "psarc_head_k6_w387_p18": dict(width=387, cycle=6, prep=18, learn_embed=False, learn_head=True, tied=False),
        "psarc_head_k6_w387_p19": dict(width=387, cycle=6, prep=19, learn_embed=False, learn_head=True, tied=False),
        "psarc_head_k6_w387_p20": dict(width=387, cycle=6, prep=20, learn_embed=False, learn_head=True, tied=False),
        "psarc_head_k6_w387_p24": dict(width=387, cycle=6, prep=24, learn_embed=False, learn_head=True, tied=False),
        "psarc_head_k6_w387_p32": dict(width=387, cycle=6, prep=32, learn_embed=False, learn_head=True, tied=False),
        "psarc_eh_untied_k6_w385_p8": dict(width=385, cycle=6, prep=8, learn_embed=True, learn_head=True, tied=False),
        "psarc_eh_untied_k6_w385_p12": dict(width=385, cycle=6, prep=12, learn_embed=True, learn_head=True, tied=False),
        "psarc_eh_untied_k6_w385_p16": dict(width=385, cycle=6, prep=16, learn_embed=True, learn_head=True, tied=False),
        "psarc_eh_tiedb_k6_w385_p0": dict(width=385, cycle=6, prep=0, learn_embed=True, learn_head=True, tied=True, tied_div_beta=True),
        "psarc_eh_tiedb_k6_w385_p8": dict(width=385, cycle=6, prep=8, learn_embed=True, learn_head=True, tied=True, tied_div_beta=True),
    }
    return base


def _logits_from_output(out, learned_head):
    if learned_head:
        return out
    d2 = ((out[:, None, :] - CODES_G[None, :, :]) ** 2).sum(-1)
    return -d2 / (2.0 * SIGMA2)


CODES_G = None


def nll(out, y, learned_head):
    logits = _logits_from_output(out, learned_head)
    return F.cross_entropy(logits, y)


def _collect(model, x_np, device):
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(x_np), 512):
            xb = torch.from_numpy(x_np[s:s + 512].astype(np.int64)).to(device)
            outs.append(model(xb).detach())
    model.train()
    return torch.cat(outs, 0)


def _ce_at(out, y, learned_head, tau):
    logits = _logits_from_output(out, learned_head)
    if learned_head:
        logits = logits / tau
    d2 = None
    if not learned_head:
        # Recompute from raw output because _logits_from_output applied tau=1.
        pass
    ce = F.cross_entropy(logits, y, reduction="sum")
    return float(ce.item()) / len(y), (logits.argmax(1) == y).float().mean().item()


def _fixed_logits(out, tau):
    d2 = ((out[:, None, :] - CODES_G[None, :, :]) ** 2).sum(-1)
    return -d2 / (2.0 * SIGMA2 * tau)


def eval_outputs(out, y, learned_head, tau=1.0):
    if learned_head:
        logits = out / tau
    else:
        logits = _fixed_logits(out, tau)
    return float(F.cross_entropy(logits, y, reduction="sum").item()) / len(y), \
        float((logits.argmax(1) == y).float().mean().item())


def evaluate(model, x_np, y_np, learned_head, device):
    out = _collect(model, x_np, device)
    y = torch.from_numpy(y_np.astype(np.int64)).to(device)
    ce, tok = eval_outputs(out, y, learned_head, 1.0)
    return ce, ce / math.log(2.0), tok, out, y


def calibration_eval(model, x_np, y_np, learned_head, device):
    out = _collect(model, x_np, device)
    y = torch.from_numpy(y_np.astype(np.int64)).to(device)
    ces = {}
    for tau in TAUS:
        ce, _ = eval_outputs(out, y, learned_head, tau)
        ces[tau] = ce
    best = min(TAUS, key=lambda t: ces[t])
    ce, tok = eval_outputs(out, y, learned_head, best)
    return best, ce / math.log(2.0), tok


def train_one(variant, cfg, seed, updates, batch, device, d, get_data,
              full_epoch_batches, learned_head, lr_hi=1e-3, lr_lo=1e-4,
              init="orth", inject_scale=7.0, ema_decays=(), save=None):
    ytr = torch.from_numpy(d["train"]["y_ids"].astype(np.int64)).to(device)
    xtr = torch.from_numpy(d["train"]["x_ids"].astype(np.int8)).to(device)
    batches, total = full_epoch_batches(seed, batch, updates if updates > 0 else None)
    idx_gpu = torch.from_numpy(batches).to(device)
    model = HybridARC(cfg, 9000 + seed, device, init=init, inject_scale=inject_scale)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_hi, weight_decay=0.01)
    plist = list(model.parameters())
    emas = {dcy: [p.detach().clone() for p in plist] for dcy in ema_decays}
    t0 = time.perf_counter()
    last_loss = float("nan")
    for step in range(total):
        idx = idx_gpu[step]
        xb = xtr[idx].long()
        yb = ytr[idx]
        out = model(xb)
        loss = nll(out, yb, learned_head)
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
        last_loss = float(loss.item())
        if (step + 1) % max(1, total // 5) == 0 or step == 0:
            print(f"{variant} s{seed} step {step+1}/{total} loss {last_loss:.4f}", flush=True)
    wall = time.perf_counter() - t0
    va_ce, va_bpc, va_tok, _, _ = evaluate(model, d["val_eval"]["x_ids"], d["val_eval"]["y_ids"], learned_head, device)
    te_ce, te_bpc, te_tok, te_out, te_y = evaluate(model, d["test_eval"]["x_ids"], d["test_eval"]["y_ids"], learned_head, device)
    tau_val, va_bpc_cal, _ = calibration_eval(model, d["val_eval"]["x_ids"], d["val_eval"]["y_ids"], learned_head, device)
    te_ce_cal, _ = eval_outputs(te_out, te_y, learned_head, tau_val)
    te_bpc_cal = te_ce_cal / math.log(2.0)
    params = int(sum(p.numel() for p in model.parameters()))
    n = cfg["width"]
    if learned_head:
        mac = (CTX + cfg["prep"]) * n * n + VOCAB * n
    else:
        mac = (CTX + cfg["prep"] + OUT_BITS) * n * n + CTX * n * 4
    row = {
        "variant": variant, "seed": seed, "width": n, "cycle": cfg["cycle"],
        "prep": cfg["prep"], "learn_embed": cfg["learn_embed"],
        "learn_head": cfg["learn_head"], "tied": cfg["tied"],
        "tied_div_beta": bool(cfg.get("tied_div_beta", False)),
        "batch": batch, "updates": total, "epoch_windows": total * batch,
        "full_epoch": bool(total * batch == len(ytr)),
        "context": CTX, "vocab": VOCAB, "out_bits": OUT_BITS,
        "sigma2": SIGMA2, "lr_hi": lr_hi, "lr_lo": lr_lo, "init": init,
        "inject_scale": inject_scale,
        "ema_decays": ";".join(str(x) for x in ema_decays),
        "params": params, "mac_per_prediction": mac,
        "final_train_loss": last_loss,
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
            if save:
                ema_path = save[:-3] + f"_{pre}.pt" if save.endswith(".pt") else save + f"_{pre}.pt"
                torch.save({"variant": variant, "seed": seed, "cfg": cfg,
                            "init": init, "inject_scale": inject_scale,
                            "weights": pre, "state_dict": model.state_dict()}, ema_path)
            va_ce, va_bpc, va_tok, _, _ = evaluate(model, d["val_eval"]["x_ids"], d["val_eval"]["y_ids"], learned_head, device)
            te_ce, te_bpc, te_tok, te_out, te_y = evaluate(model, d["test_eval"]["x_ids"], d["test_eval"]["y_ids"], learned_head, device)
            tau_val, va_bpc_cal, _ = calibration_eval(model, d["val_eval"]["x_ids"], d["val_eval"]["y_ids"], learned_head, device)
            te_ce_cal, _ = eval_outputs(te_out, te_y, learned_head, tau_val)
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
    if save:
        torch.save({"variant": variant, "seed": seed, "cfg": cfg,
                    "init": init, "inject_scale": inject_scale,
                    "weights": "raw", "state_dict": model.state_dict()}, save)
    return row


def load_dataset(name):
    if name == "next128":
        m = importlib.import_module("tinystories_data_next128")
        prefix = "psarc_hybrid_next128"
    elif name == "nextnext128":
        m = importlib.import_module("tinystories_data_nextnext128")
        prefix = "psarc_hybrid_nextnext128"
    else:
        raise ValueError(name)
    return m, prefix


def main():
    global CODES_G
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["next128", "nextnext128"], default="next128")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--updates", type=int, default=0)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--variants", default="all")
    ap.add_argument("--lr-hi", type=float, default=1e-3)
    ap.add_argument("--lr-lo", type=float, default=1e-4)
    ap.add_argument("--init", choices=["normal", "orth"], default="orth")
    ap.add_argument("--inject-scale", type=float, default=7.0)
    ap.add_argument("--ema-decays", default="")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--save-checkpoint", default="")
    args = ap.parse_args()
    m, prefix = load_dataset(args.dataset)
    CODES_G = torch.tensor(m.codebook("simplex15"), dtype=torch.float32,
                           device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    ema_decays = tuple(float(x) for x in args.ema_decays.split(",") if x.strip())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = m.get_data()
    C = configs()
    names = list(C) if args.variants == "all" else args.variants.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    rows = []
    for name in names:
        cfg = C[name]
        for seed in seeds:
            save = f"{args.save_checkpoint}_{name}_s{seed}.pt" if args.save_checkpoint else None
            row = train_one(name, cfg, seed, args.updates, args.batch, device, d,
                            m.get_data, m.full_epoch_batches, cfg["learn_head"],
                            lr_hi=args.lr_hi, lr_lo=args.lr_lo, init=args.init,
                            inject_scale=args.inject_scale, ema_decays=ema_decays,
                            save=save)
            rows.append(row)
            print(f"{name} s{seed}: val {row['val_token_acc']:.4f}/{row['val_bpc']:.4f} "
                  f"test {row['test_token_acc']:.4f}/{row['test_bpc']:.4f} "
                  f"params={row['params']} mac={row['mac_per_prediction']} "
                  f"wall={row['wall_seconds']:.1f}s", flush=True)
    with (HERE / f"{prefix}_{args.tag}_runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    summary = {}
    for name in names:
        rs = [r for r in rows if r["variant"] == name]
        summary[name] = {
            "n": len(rs), "width": rs[0]["width"], "cycle": rs[0]["cycle"],
            "prep": rs[0]["prep"], "learn_embed": rs[0]["learn_embed"],
            "learn_head": rs[0]["learn_head"], "tied": rs[0]["tied"],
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
    out = {"study": "sc_psarc_hybrid_next128_v1", "dataset": args.dataset,
           "tag": args.tag, "seeds": seeds, "updates_requested": args.updates,
           "batch": args.batch, "lr_hi": args.lr_hi, "lr_lo": args.lr_lo,
           "init": args.init, "inject_scale": args.inject_scale,
           "ema_decays": list(ema_decays), "summary": summary}
    (HERE / f"{prefix}_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
