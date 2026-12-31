"""SC-AB10 pilot: selective carry/gate, extra matrices, stability regularization.

Follows the failed sequential primary in SC-AB01/03/07. Derived sequential
fixed-W/phi/B interface on the shared 5-seed regression task (width64,
horizon16, readout times[7,11,15], 800 updates batch128). Reference is the
existing seq_fixed_prestate_full receipt (test NMSE0.000340,5/5) from
sc_pilot_main_runs.csv; packed one-shot is0.000159. New variants:
separate ingestion/autonomous W, periodic-2 W, per-unit selective gate, and
orthogonality/stability regularization. Original frozen core untouched.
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
TIMES = [7, 11, 15]
HORIZON = 16


class SCAB10Net(nn.Module):
    def __init__(self, cfg, init_seed, device):
        super().__init__()
        self.N = int(cfg["width"])
        self.horizon = HORIZON
        self.mode = cfg["mode"]
        g = torch.Generator(device="cpu")
        g.manual_seed(int(init_seed))
        self.W = nn.Parameter(torch.randn(self.N, self.N, generator=g) / math.sqrt(self.N))
        if self.mode in ("separate", "periodic2"):
            self.W2 = nn.Parameter(torch.randn(self.N, self.N, generator=g) / math.sqrt(self.N))
        if self.mode == "gate":
            self.g_w = nn.Parameter(torch.zeros(self.N))
            self.g_b = nn.Parameter(torch.zeros(self.N))
        B = torch.zeros(self.N, 1)
        B[0, 0] = 1.0
        self.register_buffer("B", B)
        self.to(device)

    def step(self, h, token, t):
        if self.mode == "separate":
            Wmat = self.W if t < PREP_TOKENS else self.W2
        elif self.mode == "periodic2":
            Wmat = self.W if (t % 2 == 0) else self.W2
        else:
            Wmat = self.W
        if token is not None:
            bx = token.view(-1, 1) @ self.B.T
            z = (h + bx) @ Wmat.T
        else:
            z = h @ Wmat.T
        a = fast_phi(z)
        if self.mode == "gate":
            g = torch.sigmoid(h * self.g_w + self.g_b)
            h2 = g * a + (1.0 - g) * h
        else:
            h2 = a
        out = (h2[:, 12] - h2[:, 13]) / SQRT2
        return h2, out

    def forward(self, tokens):
        h = torch.zeros(len(tokens), self.N, device=tokens.device)
        outs = []
        for t in range(self.horizon):
            tok = tokens[:, t] if t < PREP_TOKENS else None
            h, o = self.step(h, tok, t)
            outs.append(o)
        return torch.stack(outs, dim=1)


def eval_net(net, base, invvar, split, device):
    u, y = base[split]
    x = torch.zeros(len(u), net.N, device=device)
    x[:, :3] = torch.from_numpy(u).to(device)
    yt = torch.from_numpy(y).to(device)
    with torch.no_grad():
        pred = net(x)[:, TIMES]
        nmse = ((pred - yt) ** 2).mean(0) * invvar
    return [float(v) for v in nmse]


def train_variant(name, cfg, seed, updates, batch, device):
    base = make_data(seed, device)
    u_tr, y_tr_np = base["train"]
    tokens_tr = torch.from_numpy(u_tr).to(device)
    y_tr = torch.from_numpy(y_tr_np).to(device)
    var = y_tr.var(dim=0, unbiased=False)
    invvar = 1.0 / torch.where(var > 0, var, torch.ones_like(var))
    net = SCAB10Net(cfg, 9000 + seed, device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed + 2000)
    bidx = rng.integers(0, len(u_tr), size=(updates, batch))
    t0 = time.perf_counter()
    for step in range(updates):
        idx = bidx[step]
        out = net(tokens_tr[idx])[:, TIMES]
        loss = (((out - y_tr[idx]) ** 2) * invvar).mean()
        if cfg["mode"] == "orth_reg":
            reg = (net.W.T @ net.W - torch.eye(net.N, device=device)).pow(2).mean()
            loss = loss + 1e-3 * reg
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        frac = step / max(1, updates - 1)
        lr = 3e-4 + (3e-3 - 3e-4) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.step()
    wall = time.perf_counter() - t0
    vn = eval_net(net, base, invvar, "val", device)
    tn = eval_net(net, base, invvar, "test", device)
    params = int(sum(p.numel() for p in net.parameters()))
    mac_per_step = net.N * net.N
    if cfg["mode"] == "gate":
        mac_per_step += 2 * net.N
    mac = int(HORIZON * mac_per_step + PREP_TOKENS * net.N)
    return {
        "variant": name, "mode": cfg["mode"], "seed": seed, "width": net.N,
        "horizon": HORIZON, "times": json.dumps(TIMES), "updates": updates, "batch": batch,
        "params": params, "mac_per_example": mac,
        "val_max_nmse": max(vn), "test_max_nmse": max(tn),
        "val_nmse_per_target": json.dumps(vn), "test_nmse_per_target": json.dumps(tn),
        "pass_val_001": bool(max(vn) <= 0.01), "pass_test_001": bool(max(tn) <= 0.01),
        "wall_seconds": wall, "device": str(device),
    }


def configs():
    base = {"width": 64}
    return {
        "AB10_separate_ingest_auto": {**base, "mode": "separate"},
        "AB10_periodic2": {**base, "mode": "periodic2"},
        "AB10_selective_gate": {**base, "mode": "gate"},
        "AB10_orth_reg1e3": {**base, "mode": "orth_reg"},
    }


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
            print(f"{name} s{seed}: val={row['val_max_nmse']:.5g} test={row['test_max_nmse']:.5g} "
                  f"pass={row['pass_test_001']} params={row['params']} mac={row['mac_per_example']} "
                  f"wall={row['wall_seconds']:.1f}s", flush=True)
    with (HERE / f"sc_ab10_{args.tag}_runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    ref = list(csv.DictReader((HERE / "sc_pilot_main_runs.csv").open(encoding="utf-8")))
    ref_rows = [r for r in ref if r["variant"] == "seq_fixed_prestate_full"]
    packed_rows = [r for r in ref if r["variant"] == "packed_oneshot"]
    def stats(rs, key):
        vals = [float(r[key]) for r in rs]
        return float(np.mean(vals)), float(np.std(vals, ddof=1))
    ref_by = {int(r["seed"]): r for r in ref_rows}
    packed_by = {int(r["seed"]): r for r in packed_rows}
    summary = {
        "reference_seq_fixed_prestate": {
            "n": len(ref_rows),
            "test_max_nmse_mean": stats(ref_rows, "test_max_nmse")[0],
            "test_max_nmse_std": stats(ref_rows, "test_max_nmse")[1],
            "pass_test_001": sum(bool(r["pass_test_001"]) for r in ref_rows),
            "params": int(ref_rows[0]["params"]), "mac_per_example": int(ref_rows[0]["mac_example"] if "mac_example" in ref_rows[0] else ref_rows[0]["mac_per_example"]),
        },
        "reference_packed_oneshot": {
            "n": len(packed_rows),
            "test_max_nmse_mean": stats(packed_rows, "test_max_nmse")[0],
            "test_max_nmse_std": stats(packed_rows, "test_max_nmse")[1],
            "pass_test_001": sum(bool(r["pass_test_001"]) for r in packed_rows),
            "params": int(packed_rows[0]["params"]), "mac_per_example": int(packed_rows[0]["mac_per_example"]),
        },
        "variants": {},
    }
    for name in C:
        rs = [r for r in rows if r["variant"] == name]
        wins_seq = sum(float(r["test_max_nmse"]) < float(ref_by[int(r["seed"])]["test_max_nmse"]) for r in rs)
        wins_packed = sum(float(r["test_max_nmse"]) < float(packed_by[int(r["seed"])]["test_max_nmse"]) for r in rs)
        summary["variants"][name] = {
            "n": len(rs), "params": rs[0]["params"], "mac_per_example": rs[0]["mac_per_example"],
            "test_max_nmse_mean": float(np.mean([r["test_max_nmse"] for r in rs])),
            "test_max_nmse_std": float(np.std([r["test_max_nmse"] for r in rs], ddof=1)),
            "pass_test_001": sum(r["pass_test_001"] for r in rs),
            "paired_wins_vs_seq_fixed_prestate": wins_seq,
            "paired_wins_vs_packed": wins_packed,
        }
    out = {"study": "sc_sequential_arc_v1_ab10", "tag": args.tag,
           "seeds": seeds, "updates": args.updates, "batch": args.batch,
           "summary": summary}
    (HERE / f"sc_ab10_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
