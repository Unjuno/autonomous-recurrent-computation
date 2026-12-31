"""SC-AB04 pilot: autonomous steps T=0,1,2,4,8, branch vs commit, same vs separate W.

Derived sequential interface (NOT Original ARC one-shot semantics; frozen core
untouched): pre-state fixed-B injection phi((h+Bx)W^T), tokens u,v,w at steps
0,1,2, fixed differential readout, single target y=uv read immediately after
the prefix plus T autonomous steps F^T. Width64, 5 paired seeds0..4, 800 AdamW
updates batch128; separate-W control at T=4 uses a second matrix for autonomous
steps (2x params, same transitions). Branch (keep prefix state h_L) vs commit
(replace by F^T(h_L)) state drift and next-input divergence are measured.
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
sys.path.insert(0, str(HERE))
from run_sc_pilot import make_data, fast_phi, SQRT2, PREP_TOKENS  # noqa: E402

torch.set_num_threads(1)


class SeqAutoARC(nn.Module):
    def __init__(self, width, T, same_W, init_seed, device):
        super().__init__()
        self.N = width
        self.T = int(T)
        self.horizon = PREP_TOKENS + int(T)
        g = torch.Generator(device="cpu")
        g.manual_seed(int(init_seed))
        self.W = nn.Parameter(torch.randn(width, width, generator=g) / math.sqrt(width))
        if same_W:
            self.W_auto = self.W
        else:
            self.W_auto = nn.Parameter(torch.randn(width, width, generator=g) / math.sqrt(width))
        B0 = torch.zeros(width, 1)
        B0[0, 0] = 1.0
        self.register_buffer("B", B0)
        self.to(device)

    def ingest(self, h, token):
        x = token.view(-1, 1)
        z = (h + x @ self.B.T) @ self.W.T
        return fast_phi(z)

    def autonomous(self, h):
        return fast_phi(h @ self.W_auto.T)

    def forward_last(self, tokens):
        h = torch.zeros(len(tokens), self.N, device=tokens.device)
        for t in range(PREP_TOKENS):
            h = self.ingest(h, tokens[:, t])
        for _ in range(self.T):
            h = self.autonomous(h)
        return (h[:, 12] - h[:, 13]) / SQRT2, h

    def prefix_state(self, tokens):
        h = torch.zeros(len(tokens), self.N, device=tokens.device)
        for t in range(PREP_TOKENS):
            h = self.ingest(h, tokens[:, t])
        return h

    def apply_FT(self, h, T):
        for _ in range(T):
            h = self.autonomous(h)
        return h


def evaluate(model, base, invvar, split, device):
    tokens = torch.from_numpy(base[split][0]).to(device)
    y = torch.from_numpy(base[split][1][:, 1]).to(device)
    with torch.no_grad():
        pred, h = model.forward_last(tokens)
        loss = float((((pred - y) ** 2) * invvar).mean().item())
    return loss


def branch_commit_metrics(model, base, seed, device):
    tokens = torch.from_numpy(base["test"][0]).to(device)
    B = len(tokens)
    with torch.no_grad():
        h0 = model.prefix_state(tokens)
        hT = model.apply_FT(h0, model.T)
        norm0 = h0.norm(dim=1).clamp_min(1e-8)
        drift = float(((hT - h0).norm(dim=1) / norm0).mean().item())
        rng = np.random.default_rng(seed + 4404)
        xnext = torch.from_numpy(rng.uniform(-0.4, 0.4, B).astype(np.float32)).to(device)
        hb = model.ingest(h0, xnext)
        hc = model.ingest(hT, xnext)
        nxt_diff = float(((hb - hc).norm(dim=1) / hb.norm(dim=1).clamp_min(1e-8)).mean().item())
        ob = (hb[:, 12] - hb[:, 13]) / SQRT2
        oc = (hc[:, 12] - hc[:, 13]) / SQRT2
        out_diff = float((ob - oc).abs().mean().item())
    return drift, nxt_diff, out_diff


def train_variant(name, cfg, seed, updates, batch, device):
    base = make_data(seed, device)
    tokens_tr = torch.from_numpy(base["train"][0]).to(device)
    y_tr = torch.from_numpy(base["train"][1][:, 1]).to(device)
    var = y_tr.var(unbiased=False).clamp_min(1e-8)
    invvar = 1.0 / var
    model = SeqAutoARC(cfg["width"], cfg["T"], cfg["same_W"], 9000 + seed, device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed + 2000)
    bidx = rng.integers(0, len(tokens_tr), size=(updates, batch))
    t0 = time.perf_counter()
    for step in range(updates):
        idx = bidx[step]
        pred, _ = model.forward_last(tokens_tr[idx])
        loss = (((pred - y_tr[idx]) ** 2) * invvar).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        frac = step / max(1, updates - 1)
        lr = 3e-4 + (3e-3 - 3e-4) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.step()
    wall = time.perf_counter() - t0
    vn = evaluate(model, base, invvar, "val", device)
    tn = evaluate(model, base, invvar, "test", device)
    drift, next_diff, out_diff = branch_commit_metrics(model, base, seed, device)
    params = int(sum(p.numel() for p in model.parameters()))
    mac = int((PREP_TOKENS + cfg["T"]) * cfg["width"] * cfg["width"] + PREP_TOKENS * cfg["width"])
    return {
        "variant": name, "seed": seed, "T": cfg["T"], "same_W": cfg["same_W"],
        "width": cfg["width"], "horizon": PREP_TOKENS + cfg["T"],
        "readout_time": PREP_TOKENS - 1 + cfg["T"], "updates": updates, "batch": batch,
        "params": params, "mac_per_example": mac,
        "val_nmse": vn, "test_nmse": tn,
        "pass_val_001": bool(vn <= 0.01), "pass_test_001": bool(tn <= 0.01),
        "branch_commit_state_drift_ratio": drift,
        "branch_commit_next_input_state_rel_diff": next_diff,
        "branch_commit_next_input_readout_abs_diff": out_diff,
        "wall_seconds": wall, "device": str(device),
    }


def configs():
    base = {"width": 64, "T": 0, "same_W": True}
    C = {}
    for T in (0, 1, 2, 4, 8):
        C[f"T{T}_sameW"] = {**base, "T": T}
    C["T4_separateW"] = {**base, "T": 4, "same_W": False}
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--updates", type=int, default=800)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(x) for x in args.seeds.split(",")]
    C = configs()
    rows = []
    for name, cfg in C.items():
        for seed in seeds:
            row = train_variant(name, cfg, seed, args.updates, args.batch, device)
            rows.append(row)
            print(f"{name} s{seed}: val={row['val_nmse']:.5g} test={row['test_nmse']:.5g} "
                  f"pass={row['pass_test_001']} drift={row['branch_commit_state_drift_ratio']:.4g} "
                  f"nextdiff={row['branch_commit_next_input_state_rel_diff']:.4g} "
                  f"params={row['params']} mac={row['mac_per_example']} wall={row['wall_seconds']:.1f}s",
                  flush=True)
    with (HERE / f"sc_ab04_{args.tag}_runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for name in C:
        rs = [r for r in rows if r["variant"] == name]
        summary[name] = {
            "n": len(rs), "T": rs[0]["T"], "same_W": rs[0]["same_W"],
            "params": rs[0]["params"], "mac_per_example": rs[0]["mac_per_example"],
            "test_nmse_mean": float(np.mean([r["test_nmse"] for r in rs])),
            "test_nmse_std": float(np.std([r["test_nmse"] for r in rs], ddof=1)),
            "val_nmse_mean": float(np.mean([r["val_nmse"] for r in rs])),
            "pass_test_001": sum(bool(r["pass_test_001"]) for r in rs),
            "state_drift_ratio_mean": float(np.mean([r["branch_commit_state_drift_ratio"] for r in rs])),
            "next_input_state_rel_diff_mean": float(np.mean([r["branch_commit_next_input_state_rel_diff"] for r in rs])),
            "next_input_readout_abs_diff_mean": float(np.mean([r["branch_commit_next_input_readout_abs_diff"] for r in rs])),
        }
    out = {"study": "sc_sequential_arc_v1_ab04", "tag": args.tag,
           "seeds": seeds, "updates": args.updates, "batch": args.batch,
           "summary": summary}
    (HERE / f"sc_ab04_{args.tag}_summary.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
